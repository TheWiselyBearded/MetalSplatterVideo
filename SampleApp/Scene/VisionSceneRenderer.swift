#if os(visionOS)

import CompositorServices
import Metal
import MetalSplatter
import os
import SampleBoxRenderer
import simd
import Spatial
import SwiftUI

extension LayerRenderer.Clock.Instant.Duration {
    var timeInterval: TimeInterval {
        let nanoseconds = TimeInterval(components.attoseconds / 1_000_000_000)
        return TimeInterval(components.seconds) + (nanoseconds / TimeInterval(NSEC_PER_SEC))
    }
}

class VisionSceneRenderer {
    private static let log =
        Logger(subsystem: Bundle.main.bundleIdentifier!,
               category: "VisionSceneRenderer")

    let layerRenderer: LayerRenderer
    let device: MTLDevice
    let commandQueue: MTLCommandQueue

    var model: ModelIdentifier?
    var modelRenderer: (any ModelRenderer)?

    let inFlightSemaphore = DispatchSemaphore(value: Constants.maxSimultaneousRenders)

    var lastRotationUpdateTimestamp: Date? = nil
    var rotation: Angle = .zero

    let arSession: ARKitSession
    let worldTracking: WorldTrackingProvider
    
    // Sequence management - KEYFRAME CACHE (gsplay-style interpolation)
    // LRU cache of loaded keyframes for smooth interpolation between frames
    // Instead of hard-swapping frames, we interpolate between cached keyframes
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
    private var frameReady = false  // True when keyframes are loaded and ready to render

    // Frame ready callback
    var onFrameReady: (() -> Void)?

    // Frame loading synchronization - track which frames are currently being loaded
    private var framesBeingLoaded: Set<Int> = []
    private let loadingLock = NSLock()

    // Cache synchronization - protects keyframeCache and keyframeLRU from concurrent access
    private let cacheLock = NSLock()

    // GPU synchronization - track last render command buffer for efficient waiting
    private let gpuSyncQueue = DispatchQueue(label: "com.metalsplatter.gpuSync", qos: .userInitiated)
    private var lastRenderCommandBuffer: MTLCommandBuffer?
    private let commandBufferLock = NSLock()

    init(_ layerRenderer: LayerRenderer) {
        self.layerRenderer = layerRenderer
        self.device = layerRenderer.device
        self.commandQueue = self.device.makeCommandQueue()!

        worldTracking = WorldTrackingProvider()
        arSession = ARKitSession()
    }
    
    deinit {
        stopSequence()
        Task { @MainActor in
            SequenceNavigationManager.shared.setVisionRenderer(nil)
            SequenceNavigationManager.shared.shouldShowControls = false
        }
    }

    // Public accessor for frame readiness (used by auto-play to wait for frame loads)
    var isFrameReady: Bool {
        return frameReady
    }

    func load(_ model: ModelIdentifier?) async throws {
        guard model != self.model else { return }
        
        // Clean up previous sequence
        stopSequence()
        self.model = model

        modelRenderer = nil
        switch model {
        case .gaussianSplat(let url):
            let splat = try SplatRenderer(device: device,
                                          colorFormat: layerRenderer.configuration.colorFormat,
                                          depthFormat: layerRenderer.configuration.depthFormat,
                                          sampleCount: 1,
                                          maxViewCount: layerRenderer.properties.viewCount,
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
            cacheLock.lock()
            modelRenderer = keyframeCache[0]
            cacheLock.unlock()

            // Register for navigation and show control window
            await MainActor.run {
                SequenceNavigationManager.shared.setVisionRenderer(self)
                SequenceNavigationManager.shared.shouldShowControls = true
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
            cacheLock.lock()
            modelRenderer = keyframeCache[0]
            cacheLock.unlock()

            // Register for navigation and show control window
            await MainActor.run {
                SequenceNavigationManager.shared.setVisionRenderer(self)
                SequenceNavigationManager.shared.shouldShowControls = true
            }
        case .sampleBox:
            modelRenderer = try! SampleBoxRenderer(device: device,
                                                   colorFormat: layerRenderer.configuration.colorFormat,
                                                   depthFormat: layerRenderer.configuration.depthFormat,
                                                   sampleCount: 1,
                                                   maxViewCount: layerRenderer.properties.viewCount,
                                                   maxSimultaneousRenders: Constants.maxSimultaneousRenders)
        case .none:
            break
        }
    }
    
    private func stopSequence() {
        sequenceManager = nil
        cacheLock.lock()
        keyframeCache.removeAll()
        keyframeLRU.removeAll()
        currentKeyframeIndex = 0
        nextKeyframeIndex = 0
        interpolationFactor = 0.0
        cacheLock.unlock()
        frameReady = false
    }

    /// Load a keyframe into the cache
    private func loadKeyframeIntoCache(frameIndex: Int) async throws {
        guard let manager = sequenceManager else { return }

        // Check if already cached (with lock)
        cacheLock.lock()
        if keyframeCache[frameIndex] != nil {
            // Update LRU: move to end (most recently used)
            keyframeLRU.removeAll { $0 == frameIndex }
            keyframeLRU.append(frameIndex)
            cacheLock.unlock()
            return
        }

        // Evict oldest if cache is full (still holding lock)
        if keyframeCache.count >= maxKeyframeCacheSize {
            evictOldestKeyframe()
        }
        cacheLock.unlock()

        // Create new renderer for this keyframe (outside lock - expensive operation)
        let renderer = try SplatRenderer(device: device,
                                        colorFormat: layerRenderer.configuration.colorFormat,
                                        depthFormat: layerRenderer.configuration.depthFormat,
                                        sampleCount: 1,
                                        maxViewCount: layerRenderer.properties.viewCount,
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

        // Add to cache (with lock)
        cacheLock.lock()
        keyframeCache[frameIndex] = renderer
        keyframeLRU.append(frameIndex)
        let cacheCount = keyframeCache.count
        cacheLock.unlock()

        Self.log.info("✅ Cached keyframe \(frameIndex) (\(renderer.splatCount) points) | Cache size: \(cacheCount)/\(self.maxKeyframeCacheSize)")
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
                Self.log.info("🗑️ Evicted keyframe \(frameIndex) from cache | Cache size: \(self.keyframeCache.count)/\(self.maxKeyframeCacheSize)")
                return
            }
        }

        // If all frames are protected, evict the oldest anyway (shouldn't happen normally)
        let oldestIndex = keyframeLRU.removeFirst()
        keyframeCache.removeValue(forKey: oldestIndex)
        Self.log.warning("⚠️ Force-evicted protected keyframe \(oldestIndex)")
    }


    func navigateSequenceFrame(forward: Bool) async {
        // Prevent concurrent navigation calls
        guard !isNavigating else {
            Self.log.warning("Navigation already in progress, skipping")
            return
        }

        guard let manager = sequenceManager else {
            Self.log.warning("No sequence manager available")
            return
        }

        isNavigating = true
        defer { isNavigating = false }

        let navigationStartTime = Date()
        let frameCount = manager.frameCount

        // Calculate target frame index (read current index with lock)
        cacheLock.lock()
        let currentIdx = currentKeyframeIndex
        cacheLock.unlock()

        let targetFrameIndex: Int
        if forward {
            targetFrameIndex = (currentIdx + 1) % frameCount
        } else {
            targetFrameIndex = (currentIdx - 1 + frameCount) % frameCount
        }

        Self.log.info("🔄 NAVIGATION: Frame \(currentIdx + 1) → \(targetFrameIndex + 1)/\(frameCount)")

        do {
            // Load target keyframe if not cached (check with lock)
            cacheLock.lock()
            let targetCached = keyframeCache[targetFrameIndex] != nil
            cacheLock.unlock()

            if !targetCached {
                Self.log.info("⏳ Loading keyframe \(targetFrameIndex)...")
                try await loadKeyframeIntoCache(frameIndex: targetFrameIndex)
            }

            // Get current camera position from the active keyframe for sorting (with lock)
            cacheLock.lock()
            let currentRenderer = keyframeCache[currentIdx]
            let targetRenderer = keyframeCache[targetFrameIndex]
            cacheLock.unlock()

            let cameraPosition = currentRenderer?.cameraWorldPosition ?? SIMD3<Float>(0, 0, -5)
            let cameraForward = currentRenderer?.cameraWorldForward ?? SIMD3<Float>(0, 0, 1)

            // Sort the target keyframe for current camera position BEFORE switching
            // This prevents flickering from unsorted splats on first render
            if let target = targetRenderer {
                await target.sortForCamera(position: cameraPosition, forward: cameraForward)
            }

            // Also prefetch the next frame for smooth playback
            let prefetchIndex = forward
                ? (targetFrameIndex + 1) % frameCount
                : (targetFrameIndex - 1 + frameCount) % frameCount

            cacheLock.lock()
            let prefetchCached = keyframeCache[prefetchIndex] != nil
            cacheLock.unlock()

            if !prefetchCached {
                // Load in background without blocking
                Task {
                    do {
                        try await self.loadKeyframeIntoCache(frameIndex: prefetchIndex)
                    } catch {
                        Self.log.warning("Prefetch failed for frame \(prefetchIndex): \(error.localizedDescription)")
                    }
                }
            }

            // Wait for GPU to finish with current buffers before changing interpolation state
            await waitForGPUSync()

            // Update interpolation state
            currentKeyframeIndex = targetFrameIndex
            nextKeyframeIndex = targetFrameIndex  // Start at pure keyframe (no interpolation)
            interpolationFactor = 0.0

            // Update sequence manager position
            manager.reset()
            for _ in 0..<targetFrameIndex {
                manager.advanceToNextFrame()
            }

            frameReady = true

            let totalNavTime = -navigationStartTime.timeIntervalSinceNow
            cacheLock.lock()
            let cacheCount = keyframeCache.count
            cacheLock.unlock()
            Self.log.info("✅ NAVIGATION COMPLETE: Frame \(targetFrameIndex + 1)/\(frameCount) | Time: \(String(format: "%.3f", totalNavTime))s | Cache: \(cacheCount)/\(self.maxKeyframeCacheSize)")

            // Notify listeners
            onFrameReady?()
        } catch {
            Self.log.error("❌ NAVIGATION FAILED: \(error.localizedDescription)")
        }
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

    /// Set interpolation between two keyframes (NON-BLOCKING)
    /// Updates state based on which frames are cached:
    /// - Both cached: Full interpolation
    /// - Only lower cached: Show lower frame (no interpolation)
    /// - Neither cached: Keep current state, trigger prefetch
    func setInterpolation(lowerFrame: Int, upperFrame: Int, t: Float) async {
        guard sequenceManager != nil else { return }

        // Take snapshot of cache state (with lock for thread safety)
        cacheLock.lock()
        let lowerCached = keyframeCache[lowerFrame] != nil
        let upperCached = keyframeCache[upperFrame] != nil
        let currentRenderer = keyframeCache[currentKeyframeIndex]
        let lowerRenderer = keyframeCache[lowerFrame]
        let cachedKeys = Array(keyframeCache.keys)
        let currentIdx = currentKeyframeIndex
        cacheLock.unlock()

        let cameraPosition = currentRenderer?.cameraWorldPosition ?? SIMD3<Float>(0, 0, -5)
        let cameraForward = currentRenderer?.cameraWorldForward ?? SIMD3<Float>(0, 0, 1)

        // Trigger prefetch for uncached frames (non-blocking background load)
        if !lowerCached || !upperCached {
            await prefetchFrames([lowerFrame, upperFrame])
        }

        // Update state based on what's available
        if lowerCached {
            // Sort the frame if we're switching to a different one
            if lowerFrame != currentIdx, let targetRenderer = lowerRenderer {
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
            for cachedFrame in cachedKeys {
                // Prefer highest cached frame <= lowerFrame (closest to target without going past)
                if cachedFrame <= lowerFrame {
                    if bestFrame == nil || cachedFrame > bestFrame! {
                        bestFrame = cachedFrame
                    }
                }
            }
            // If no frame <= lowerFrame is cached, use highest cached frame as fallback
            if bestFrame == nil {
                bestFrame = cachedKeys.max()
            }

            if let best = bestFrame, best != currentIdx {
                // Sort the frame before switching to it (get renderer with lock)
                cacheLock.lock()
                let targetRenderer = keyframeCache[best]
                cacheLock.unlock()
                if let target = targetRenderer {
                    await target.sortForCamera(position: cameraPosition, forward: cameraForward)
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
            // Check if already cached (with cache lock)
            cacheLock.lock()
            let alreadyCached = keyframeCache[frameIndex] != nil
            cacheLock.unlock()

            // Check if already being loaded (with loading lock)
            loadingLock.lock()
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

    func startRenderLoop() {
        Task {
            do {
                try await arSession.run([worldTracking])
            } catch {
                fatalError("Failed to initialize ARSession")
            }

            let renderThread = Thread {
                self.renderLoop()
            }
            renderThread.name = "Render Thread"
            renderThread.start()
        }
    }

    private func viewports(drawable: LayerRenderer.Drawable, deviceAnchor: DeviceAnchor?) -> [ModelRendererViewportDescriptor] {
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
        // Rotate 180 degrees around Y axis to face the user (model was facing away)
        let faceForwardRotation = matrix4x4_rotation(radians: .pi, axis: SIMD3<Float>(0, 1, 0))
        // Scale down by 2/3
        let scalingMatrix = matrix4x4_scale(2.0/3.0, 2.0/3.0, 2.0/3.0)

        let simdDeviceAnchor = deviceAnchor?.originFromAnchorTransform ?? matrix_identity_float4x4

        return drawable.views.enumerated().map { (index, view) in
            let userViewpointMatrix = (simdDeviceAnchor * view.transform).inverse
            // New method to get the projection matrix (replaces deprecated tangents)
            let projectionMatrix = drawable.computeProjection(viewIndex: index)
            let screenSize = SIMD2(x: Int(view.textureMap.viewport.width),
                                   y: Int(view.textureMap.viewport.height))
            return ModelRendererViewportDescriptor(viewport: view.textureMap.viewport,
                                                   projectionMatrix: projectionMatrix,
                                                   viewMatrix: userViewpointMatrix * translationMatrix * rotationMatrix * faceForwardRotation * scalingMatrix * commonUpCalibration,
                                                   screenSize: screenSize)
        }
    }

    private func updateRotation() {
        let now = Date()
        defer {
            lastRotationUpdateTimestamp = now
        }

        guard let lastRotationUpdateTimestamp else { return }
        rotation += Constants.rotationPerSecond * now.timeIntervalSince(lastRotationUpdateTimestamp)
    }

    func renderFrame() {
        renderCounter += 1
        let renderNumber = renderCounter

        guard let frame = layerRenderer.queryNextFrame() else { return }

        frame.startUpdate()
        frame.endUpdate()

        guard let timing = frame.predictTiming() else { return }
        LayerRenderer.Clock().wait(until: timing.optimalInputTime)

        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            fatalError("Failed to create command buffer")
        }

        guard let drawable = frame.queryDrawable() else { return }

        _ = inFlightSemaphore.wait(timeout: DispatchTime.distantFuture)

        frame.startSubmission()

        let time = LayerRenderer.Clock.Instant.epoch.duration(to: drawable.frameTiming.presentationTime).timeInterval
        let deviceAnchor = worldTracking.queryDeviceAnchor(atTimestamp: time)

        drawable.deviceAnchor = deviceAnchor

        let semaphore = inFlightSemaphore
        commandBuffer.addCompletedHandler { (_ commandBuffer)-> Swift.Void in
            semaphore.signal()
        }

        let viewports = self.viewports(drawable: drawable, deviceAnchor: deviceAnchor)

        // KEYFRAME INTERPOLATION: Get the cached keyframes for rendering (with lock for thread safety)
        let renderer: SplatRenderer?
        cacheLock.lock()
        let currentKeyframe = keyframeCache[currentKeyframeIndex]
        let nextKeyframe = keyframeCache[nextKeyframeIndex]
        let currentIdx = currentKeyframeIndex
        let nextIdx = nextKeyframeIndex
        let interpFactor = interpolationFactor
        cacheLock.unlock()

        if let current = currentKeyframe, current.splatCount > 0 {
            // Render directly from the cached keyframe
            renderer = current

            // Set up interpolation (using captured values for consistency)
            let shouldInterpolate = nextKeyframe != nil && nextIdx != currentIdx
            current.useInterpolation = shouldInterpolate
            current.interpolationFactor = interpFactor

            // Bind the next keyframe's buffer for interpolation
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
            drawable.encodePresent(commandBuffer: commandBuffer)
            commandBuffer.commit()
            frame.endSubmission()
            return
        }

        guard let renderer = renderer else {
            drawable.encodePresent(commandBuffer: commandBuffer)
            commandBuffer.commit()
            frame.endSubmission()
            return
        }

        do {
            try renderer.render(viewports: viewports,
                                      colorTexture: drawable.colorTextures[0],
                                      colorStoreAction: .store,
                                      depthTexture: drawable.depthTextures[0],
                                      rasterizationRateMap: drawable.rasterizationRateMaps.first,
                                      renderTargetArrayLength: layerRenderer.configuration.layout == .layered ? drawable.views.count : 1,
                                      to: commandBuffer)
            // Logging removed for performance
        } catch {
            Self.log.error("Render failed: \(error.localizedDescription)")
        }

        drawable.encodePresent(commandBuffer: commandBuffer)

        commandBuffer.commit()

        // Track this command buffer for efficient GPU sync
        commandBufferLock.lock()
        lastRenderCommandBuffer = commandBuffer
        commandBufferLock.unlock()

        frame.endSubmission()
    }

    func renderLoop() {
        while true {
            if layerRenderer.state == .invalidated {
                Self.log.warning("Layer is invalidated")
                return
            } else if layerRenderer.state == .paused {
                layerRenderer.waitUntilRunning()
                continue
            } else {
                autoreleasepool {
                    self.renderFrame()
                }
            }
        }
    }
}

#endif // os(visionOS)

