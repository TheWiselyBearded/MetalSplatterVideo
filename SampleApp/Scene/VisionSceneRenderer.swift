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

    // Actor-based cache with bounded prefetch queue (fixes 672% CPU spike)
    private let keyframeCache = KeyframeCache(maxSize: 8)

    // Renderer pool - reuses SplatRenderer objects to avoid allocation overhead
    private var rendererPool: SplatRendererPool?

    // Parallel prefetch worker tasks - allow 2 concurrent frame loads
    private var prefetchWorkerTasks: [Task<Void, Never>] = []
    private let numPrefetchWorkers = 2

    // Render snapshot - local copies for sync render loop (updated from actor)
    private var renderSnapshot = RenderSnapshot()

    // Interpolation state (internal for protocol access) - kept for SequenceNavigationProtocol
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

            // Initialize renderer pool for buffer reuse
            let pool = SplatRendererPool(
                device: device,
                colorFormat: layerRenderer.configuration.colorFormat,
                depthFormat: layerRenderer.configuration.depthFormat,
                sampleCount: 1,
                maxViewCount: layerRenderer.properties.viewCount,
                maxSimultaneousRenders: Constants.maxSimultaneousRenders,
                maxPoolSize: 10
            )
            self.rendererPool = pool
            try await pool.prewarm(count: 4)

            // Load the first keyframe into cache
            try await loadKeyframeIntoCache(frameIndex: 0)

            // Start the serial prefetch worker (ONE frame at a time)
            startPrefetchWorker()

            // Set initial state and render snapshot
            currentKeyframeIndex = 0
            nextKeyframeIndex = 0
            interpolationFactor = 0.0
            frameReady = true
            renderSnapshot = await keyframeCache.updateRenderState(currentIndex: 0, nextIndex: 0, interpolationFactor: 0.0)
            modelRenderer = await keyframeCache.get(0)

            // Register for navigation and show control window
            await MainActor.run {
                SequenceNavigationManager.shared.setVisionRenderer(self)
                SequenceNavigationManager.shared.shouldShowControls = true
            }
        case .compressedPlySequence(let directoryURL):
            // Force compressed format - skip detection
            let manager = try SplatSequenceManager(directoryURL: directoryURL, forceCompressedFormat: true)
            self.sequenceManager = manager

            // Initialize renderer pool for buffer reuse (reduces allocation overhead)
            let pool = SplatRendererPool(
                device: device,
                colorFormat: layerRenderer.configuration.colorFormat,
                depthFormat: layerRenderer.configuration.depthFormat,
                sampleCount: 1,
                maxViewCount: layerRenderer.properties.viewCount,
                maxSimultaneousRenders: Constants.maxSimultaneousRenders,
                maxPoolSize: 10  // ~360MB budget
            )
            self.rendererPool = pool

            // Prewarm pool with a few renderers to avoid allocation during playback
            try await pool.prewarm(count: 4)

            // Load the first keyframe into cache
            try await loadKeyframeIntoCache(frameIndex: 0)

            // Start the serial prefetch worker (ONE frame at a time)
            startPrefetchWorker()

            // Set initial state and render snapshot
            currentKeyframeIndex = 0
            nextKeyframeIndex = 0
            interpolationFactor = 0.0
            frameReady = true
            renderSnapshot = await keyframeCache.updateRenderState(currentIndex: 0, nextIndex: 0, interpolationFactor: 0.0)
            modelRenderer = await keyframeCache.get(0)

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
        // Cancel all prefetch workers
        for task in prefetchWorkerTasks {
            task.cancel()
        }
        prefetchWorkerTasks.removeAll()

        sequenceManager = nil

        // Clear actor cache and return renderers to pool, then clear pool
        let pool = rendererPool
        Task {
            // Return all cached renderers to pool first
            let renderers = await keyframeCache.clear()
            if let pool = pool {
                for renderer in renderers {
                    await pool.release(renderer)
                }
            }
            // Then clear the pool itself
            await pool?.clear()
        }
        rendererPool = nil

        // Reset local render state
        renderSnapshot = RenderSnapshot()
        currentKeyframeIndex = 0
        nextKeyframeIndex = 0
        interpolationFactor = 0.0
        frameReady = false
    }

    /// Load a keyframe into the cache (async-safe using actor)
    private func loadKeyframeIntoCache(frameIndex: Int) async throws {
        guard let manager = sequenceManager else { return }

        // Check if already cached (async-safe)
        if await keyframeCache.contains(frameIndex) {
            await keyframeCache.touch(frameIndex)
            return
        }

        // Get renderer from pool or create new (pool eliminates allocation overhead)
        let renderer: SplatRenderer
        if let pool = rendererPool {
            renderer = try await pool.acquire()
        } else {
            // Fallback for non-pooled mode (single files, non-sequence)
            renderer = try SplatRenderer(device: device,
                                        colorFormat: layerRenderer.configuration.colorFormat,
                                        depthFormat: layerRenderer.configuration.depthFormat,
                                        sampleCount: 1,
                                        maxViewCount: layerRenderer.properties.viewCount,
                                        maxSimultaneousRenders: Constants.maxSimultaneousRenders)
        }

        // Get the URL for this frame
        let allURLs = manager.allFileURLs
        guard frameIndex < allURLs.count else {
            Self.log.error("Frame index \(frameIndex) out of bounds (count: \(allURLs.count))")
            return
        }

        let url = allURLs[frameIndex]
        Self.log.info("📦 Loading keyframe \(frameIndex) into cache: \(url.lastPathComponent)")

        try await renderer.read(from: url)

        // Sort immediately with current camera position (do this BEFORE adding to cache)
        // This eliminates the need to sort on every frame transition during playback
        let cameraPos = renderSnapshot.currentRenderer?.cameraWorldPosition ?? SIMD3<Float>(0, 0, -5)
        let cameraFwd = renderSnapshot.currentRenderer?.cameraWorldForward ?? SIMD3<Float>(0, 0, 1)
        await renderer.sortForCamera(position: cameraPos, forward: cameraFwd)

        // Add to cache (async-safe - actor handles eviction internally)
        // Release any evicted renderer back to the pool for reuse
        if let evicted = await keyframeCache.set(frameIndex, renderer: renderer) {
            await rendererPool?.release(evicted)
        }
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

        // Calculate target frame index
        let currentIdx = currentKeyframeIndex

        let targetFrameIndex: Int
        if forward {
            targetFrameIndex = (currentIdx + 1) % frameCount
        } else {
            targetFrameIndex = (currentIdx - 1 + frameCount) % frameCount
        }

        Self.log.info("🔄 NAVIGATION: Frame \(currentIdx + 1) → \(targetFrameIndex + 1)/\(frameCount)")

        do {
            // Load target keyframe if not cached (async-safe)
            let targetCached = await keyframeCache.contains(targetFrameIndex)

            if !targetCached {
                Self.log.info("⏳ Loading keyframe \(targetFrameIndex)...")
                try await loadKeyframeIntoCache(frameIndex: targetFrameIndex)
            }

            // Get current camera position from the active keyframe for sorting
            let currentRenderer = await keyframeCache.get(currentIdx)
            let targetRenderer = await keyframeCache.get(targetFrameIndex)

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

            let prefetchCached = await keyframeCache.contains(prefetchIndex)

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

            // Update interpolation state and render snapshot
            currentKeyframeIndex = targetFrameIndex
            nextKeyframeIndex = targetFrameIndex  // Start at pure keyframe (no interpolation)
            interpolationFactor = 0.0

            // Update render snapshot from actor
            renderSnapshot = await keyframeCache.updateRenderState(
                currentIndex: targetFrameIndex,
                nextIndex: targetFrameIndex,
                interpolationFactor: 0.0
            )

            // Update sequence manager position
            manager.reset()
            for _ in 0..<targetFrameIndex {
                manager.advanceToNextFrame()
            }

            frameReady = true

            let totalNavTime = -navigationStartTime.timeIntervalSinceNow
            let cacheCount = await keyframeCache.count
            Self.log.info("✅ NAVIGATION COMPLETE: Frame \(targetFrameIndex + 1)/\(frameCount) | Time: \(String(format: "%.3f", totalNavTime))s | Cache: \(cacheCount)/4")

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
    ///
    /// PERFORMANCE: Frames are pre-sorted during load, so no sorting needed here.
    /// Uses batched actor call to reduce async overhead from 7+ calls to 1-2.
    func setInterpolation(lowerFrame: Int, upperFrame: Int, t: Float) async {
        guard sequenceManager != nil else { return }

        // Batched query - single actor call instead of 5+ separate calls
        let state = await keyframeCache.getInterpolationState(
            lowerFrame: lowerFrame,
            upperFrame: upperFrame,
            currentIndex: currentKeyframeIndex
        )

        let currentIdx = currentKeyframeIndex

        // Update state based on what's available
        // NOTE: Sorting removed - frames are pre-sorted during load in loadKeyframeIntoCache()
        if state.lowerCached {
            currentKeyframeIndex = lowerFrame
            if state.upperCached {
                // Both frames ready - enable interpolation
                nextKeyframeIndex = upperFrame
                interpolationFactor = max(0, min(1, t))
            } else {
                // Only lower frame ready - show it without interpolation
                nextKeyframeIndex = lowerFrame
                interpolationFactor = 0.0
            }

            // Update render snapshot from actor
            renderSnapshot = await keyframeCache.updateRenderState(
                currentIndex: currentKeyframeIndex,
                nextIndex: nextKeyframeIndex,
                interpolationFactor: interpolationFactor
            )
        } else {
            // Neither requested frame is cached - find the best available cached frame
            // This ensures playback shows progress even when loading can't keep up
            var bestFrame: Int? = nil
            for cachedFrame in state.cachedKeys {
                // Prefer highest cached frame <= lowerFrame (closest to target without going past)
                if cachedFrame <= lowerFrame {
                    if bestFrame == nil || cachedFrame > bestFrame! {
                        bestFrame = cachedFrame
                    }
                }
            }
            // If no frame <= lowerFrame is cached, use highest cached frame as fallback
            if bestFrame == nil {
                bestFrame = state.cachedKeys.max()
            }

            if let best = bestFrame, best != currentIdx {
                currentKeyframeIndex = best
                nextKeyframeIndex = best
                interpolationFactor = 0.0

                // Update render snapshot from actor
                renderSnapshot = await keyframeCache.updateRenderState(
                    currentIndex: best,
                    nextIndex: best,
                    interpolationFactor: 0.0
                )
            }
        }
    }

    // MARK: - Serial Prefetch System (Fixes 672% CPU Spike)

    /// Start parallel prefetch workers. Called once when sequence starts.
    /// Multiple workers allow concurrent frame loading while maintaining backpressure.
    private func startPrefetchWorker() {
        // Cancel any existing workers
        for task in prefetchWorkerTasks {
            task.cancel()
        }
        prefetchWorkerTasks.removeAll()

        // Spawn multiple workers
        for workerIndex in 0..<numPrefetchWorkers {
            let task = Task.detached(priority: .utility) { [weak self] in
                Self.log.info("🔄 Prefetch worker \(workerIndex) started")

                while !Task.isCancelled {
                    guard let self = self, self.sequenceManager != nil else {
                        break
                    }

                    // Get next frame from queue (actor handles concurrency)
                    guard let frameIndex = await self.keyframeCache.getNextPrefetch() else {
                        // No work - sleep briefly and check again
                        try? await Task.sleep(nanoseconds: 50_000_000)  // 50ms
                        continue
                    }

                    // Load the frame
                    do {
                        try await self.loadKeyframeIntoCache(frameIndex: frameIndex)
                    } catch {
                        Self.log.warning("⚠️ Worker \(workerIndex): Prefetch failed for frame \(frameIndex): \(error.localizedDescription)")
                    }

                    // Mark load complete so next frame can be fetched
                    await self.keyframeCache.finishLoading(frameIndex: frameIndex)
                }

                Self.log.info("🛑 Prefetch worker \(workerIndex) stopped")
            }
            prefetchWorkerTasks.append(task)
        }
    }

    /// Request frames to be prefetched. Non-blocking: just adds to queue.
    /// The serial worker will load them one at a time.
    func prefetchFrames(_ frameIndices: [Int]) async {
        for frameIndex in frameIndices {
            _ = await keyframeCache.requestPrefetch(frameIndex)
        }
    }

    /// Check if we have enough frames buffered ahead (for backpressure)
    func hasEnoughBuffer(currentFrame: Int) async -> Bool {
        guard let manager = sequenceManager else { return true }
        return await keyframeCache.hasEnoughBuffer(currentFrame: currentFrame, frameCount: manager.frameCount)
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

        // KEYFRAME INTERPOLATION: Use pre-copied render snapshot (no locks, no await)
        let renderer: SplatRenderer?
        let snapshot = renderSnapshot  // Local copy of value type

        if let current = snapshot.currentRenderer, current.splatCount > 0 {
            // Render directly from the cached keyframe
            renderer = current

            // Set up interpolation
            current.useInterpolation = snapshot.shouldInterpolate
            current.interpolationFactor = snapshot.interpolationFactor

            // Bind the next keyframe's buffer for interpolation
            if let next = snapshot.nextRenderer, snapshot.shouldInterpolate {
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

