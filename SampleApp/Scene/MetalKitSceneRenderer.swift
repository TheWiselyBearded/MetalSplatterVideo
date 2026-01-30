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

    // Actor-based cache for async-safe access (replaces NSLock which caused thread pool starvation)
    // Increased cache size from 4 to 8 for better buffering during playback
    private let keyframeCache = KeyframeCache(maxSize: 8)

    // Renderer pool - reuses SplatRenderer objects to avoid allocation overhead
    private var rendererPool: SplatRendererPool?

    // Parallel prefetch workers - allow 2 concurrent frame loads (still prevents unbounded CPU spike)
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
    private var frameReady = false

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

            // Initialize renderer pool for buffer reuse
            let pool = SplatRendererPool(
                device: device,
                colorFormat: metalKitView.colorPixelFormat,
                depthFormat: metalKitView.depthStencilPixelFormat,
                sampleCount: metalKitView.sampleCount,
                maxViewCount: 1,
                maxSimultaneousRenders: Constants.maxSimultaneousRenders,
                maxPoolSize: 10
            )
            self.rendererPool = pool
            try await pool.prewarm(count: 4)

            // Load the first keyframe into cache
            try await loadKeyframeIntoCache(frameIndex: 0)

            // Set initial state and render snapshot
            currentKeyframeIndex = 0
            nextKeyframeIndex = 0
            interpolationFactor = 0.0
            frameReady = true
            renderSnapshot = await keyframeCache.updateRenderState(currentIndex: 0, nextIndex: 0, interpolationFactor: 0.0)
            modelRenderer = await keyframeCache.get(0)

            // Start serial prefetch worker for smooth playback
            startPrefetchWorker()

            // Register for keyboard navigation
            Task { @MainActor in
                SequenceNavigationManager.shared.setMetalKitRenderer(self)
            }
        case .compressedPlySequence(let directoryURL):
            // Force compressed format - skip detection
            let manager = try SplatSequenceManager(directoryURL: directoryURL, forceCompressedFormat: true)
            self.sequenceManager = manager

            // Initialize renderer pool for buffer reuse
            let pool = SplatRendererPool(
                device: device,
                colorFormat: metalKitView.colorPixelFormat,
                depthFormat: metalKitView.depthStencilPixelFormat,
                sampleCount: metalKitView.sampleCount,
                maxViewCount: 1,
                maxSimultaneousRenders: Constants.maxSimultaneousRenders,
                maxPoolSize: 10
            )
            self.rendererPool = pool
            try await pool.prewarm(count: 4)

            // Load the first keyframe into cache
            try await loadKeyframeIntoCache(frameIndex: 0)

            // Set initial state and render snapshot
            currentKeyframeIndex = 0
            nextKeyframeIndex = 0
            interpolationFactor = 0.0
            frameReady = true
            renderSnapshot = await keyframeCache.updateRenderState(currentIndex: 0, nextIndex: 0, interpolationFactor: 0.0)
            modelRenderer = await keyframeCache.get(0)

            // Start serial prefetch worker for smooth playback
            startPrefetchWorker()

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
        // Stop all prefetch workers first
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

    /// Start parallel prefetch workers (called once at sequence start)
    /// This replaces the old unbounded Task.detached spawning that caused 672% CPU spike.
    /// Multiple workers load frames concurrently but with a bounded limit (maxConcurrentLoads).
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
            // Fallback for non-pooled mode
            renderer = try SplatRenderer(device: device,
                                        colorFormat: metalKitView.colorPixelFormat,
                                        depthFormat: metalKitView.depthStencilPixelFormat,
                                        sampleCount: metalKitView.sampleCount,
                                        maxViewCount: 1,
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

            // Wait for GPU to finish with current buffers
            await waitForGPUSync()

            // Update interpolation state and render snapshot
            currentKeyframeIndex = targetFrameIndex
            nextKeyframeIndex = targetFrameIndex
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
        } catch {
            Self.log.error("❌ NAVIGATION FAILED: \(error.localizedDescription)")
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

    /// Prefetch frames into cache via bounded queue (non-blocking)
    /// This replaces the old unbounded Task.detached spawning that caused 672% CPU spike.
    /// Frames are added to a queue and processed serially by the prefetch worker.
    func prefetchFrames(_ frameIndices: [Int]) async {
        guard sequenceManager != nil else { return }

        for frameIndex in frameIndices {
            // Add to queue (actor handles deduplication and backpressure)
            _ = await keyframeCache.requestPrefetch(frameIndex)
        }
    }

    /// Check if we have enough frames buffered ahead of currentFrame.
    /// Used for backpressure - stops requesting prefetch if buffer is full.
    func hasEnoughBuffer(currentFrame: Int) async -> Bool {
        guard let manager = sequenceManager else { return true }
        return await keyframeCache.hasEnoughBuffer(currentFrame: currentFrame, frameCount: manager.frameCount)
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
