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
    
    // Sequence management (gsplay-style: single renderer instance, no swapping)
    private var sequenceManager: SplatSequenceManager?
    private var sequenceSplatRenderer: SplatRenderer?
    
    // Frame caching (gsplay-style: cache last successfully rendered frame)
    private var cachedRenderer: SplatRenderer?
    private var cachedFrameIndex: Int = -1
    private var isTransitioning = false
    private var transitionStartTime: Date?
    
    // Render tracking for debugging
    private var renderCounter: UInt64 = 0
    private var transitionStartRenderNumber: UInt64 = 0
    
    // Frame readiness tracking
    private var frameReady = false  // True when current frame is fully loaded and ready to render
    
    // Frame update synchronization (non-blocking, async-safe)
    private var isUpdating = false
    private let updateQueue = DispatchQueue(label: "com.metalsplatter.frameUpdate", qos: .userInitiated)
    
    // GPU synchronization - track pending command buffers
    private let gpuSyncQueue = DispatchQueue(label: "com.metalsplatter.gpuSync", qos: .userInitiated)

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
            
            let splat = try await SplatRenderer(device: device,
                                                colorFormat: metalKitView.colorPixelFormat,
                                                depthFormat: metalKitView.depthStencilPixelFormat,
                                                sampleCount: metalKitView.sampleCount,
                                                maxViewCount: 1,
                                                maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            self.sequenceSplatRenderer = splat
            
            // Load the first frame
            if let firstURL = manager.currentFileURL {
                try await splat.read(from: firstURL)
                modelRenderer = splat
            }
            
            // Register for keyboard navigation
            Task { @MainActor in
                SequenceNavigationManager.shared.setMetalKitRenderer(self)
            }
            
            // No automatic sequencing - user will control via keyboard
        case .compressedPlySequence(let directoryURL):
            // Force compressed format - skip detection
            let manager = try SplatSequenceManager(directoryURL: directoryURL, forceCompressedFormat: true)
            self.sequenceManager = manager
            
            let splat = try await SplatRenderer(device: device,
                                                colorFormat: metalKitView.colorPixelFormat,
                                                depthFormat: metalKitView.depthStencilPixelFormat,
                                                sampleCount: metalKitView.sampleCount,
                                                maxViewCount: 1,
                                                maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            self.sequenceSplatRenderer = splat
            
            // Load the first frame
            if let firstURL = manager.currentFileURL {
                try await splat.read(from: firstURL)
                modelRenderer = splat
            }
            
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
        sequenceSplatRenderer = nil
        cachedRenderer = nil
        cachedFrameIndex = -1
        isTransitioning = false
        transitionStartTime = nil
        frameReady = false
    }
    
    /// Wait for ALL GPU command buffers to complete before modifying buffers
    /// This prevents EXC_BAD_ACCESS by ensuring GPU is done with buffers
    private func waitForAllGPUWorkToComplete() async {
        // Wait for all pending command buffers to complete
        // We do this by waiting for the semaphore to be fully available
        // and then waiting a bit more to ensure GPU is truly done
        await withCheckedContinuation { continuation in
            gpuSyncQueue.async {
                // Wait for all semaphore slots to be available (all renders done)
                var acquired = 0
                for _ in 0..<Constants.maxSimultaneousRenders {
                    let result = self.inFlightSemaphore.wait(timeout: .now() + 2.0)
                    if result == .success {
                        acquired += 1
                    }
                }
                // Release all slots
                for _ in 0..<acquired {
                    self.inFlightSemaphore.signal()
                }
                // Additional wait to ensure GPU has finished all work
                Thread.sleep(forTimeInterval: 0.1) // 100ms safety margin
                continuation.resume()
            }
        }
    }
    
    
    func navigateSequenceFrame(forward: Bool) async {
        guard let manager = sequenceManager,
              let splat = sequenceSplatRenderer else { return }
        
        let currentFrameIndex = manager.currentFrameNumber - 1
        
        // Mark transition as starting
        isTransitioning = true
        frameReady = false  // Frame is not ready during loading
        transitionStartTime = Date()
        transitionStartRenderNumber = renderCounter
        Self.log.info("🔄 TRANSITION START: Frame \(currentFrameIndex + 1)/\(manager.frameCount) | Render #\(self.renderCounter)")
        
        if forward {
            manager.advanceToNextFrame()
        } else {
            manager.advanceToPreviousFrame()
        }
        
        guard let nextURL = manager.currentFileURL else {
            Self.log.warning("No URL found for frame")
            isTransitioning = false
            frameReady = false
            transitionStartTime = nil
            return
        }
        
        // Serialize frame updates (non-blocking - don't block render loop)
        let canUpdate = await withCheckedContinuation { continuation in
            updateQueue.async {
                if self.isUpdating {
                    continuation.resume(returning: false)
                } else {
                    self.isUpdating = true
                    continuation.resume(returning: true)
                }
            }
        }
        
        guard canUpdate else {
            Self.log.warning("Frame update already in progress, skipping")
            isTransitioning = false
            frameReady = false
            transitionStartTime = nil
            return
        }
        
        defer {
            updateQueue.async {
                self.isUpdating = false
            }
        }
        
        // STEP 1: Wait for ALL GPU work to complete before modifying buffers
        // This prevents EXC_BAD_ACCESS - GPU must finish reading buffers before we modify them
        Self.log.info("⏳ Waiting for GPU to complete all work...")
        await waitForAllGPUWorkToComplete()
        Self.log.info("✅ GPU work complete - safe to modify buffers")
        
        let loadStartTime = Date()
        
        do {
            // Get file size for logging
            let fileAttributes = try? FileManager.default.attributesOfItem(atPath: nextURL.path)
            let fileSize = (fileAttributes?[.size] as? Int64) ?? 0
            let fileSizeMB = Double(fileSize) / (1024.0 * 1024.0)
            
            // Cache current frame before updating (gsplay-style: cache before data update)
            if splat.splatCount > 0 {
                cacheFrame(renderer: splat, frameIndex: cachedFrameIndex >= 0 ? cachedFrameIndex : (currentFrameIndex - 1))
            }
            
            // STEP 2: Reset and pre-allocate buffer with generous capacity
            // Pre-allocation prevents buffer reallocation during load (which causes crashes)
            let resetStartTime = Date()
            // Use 2x the previous frame size to avoid reallocation if new frame is larger
            let estimatedPointCount = splat.splatCount > 0 ? (splat.splatCount * 2) : 2_000_000
            splat.resetAndPrepareForNewFrame(expectedPointCount: estimatedPointCount)
            let resetDuration = -resetStartTime.timeIntervalSinceNow
            
            let readStartTime = Date()
            try await splat.read(from: nextURL)
            let readDuration = -readStartTime.timeIntervalSinceNow
            
            // STEP 3: Check if loaded frame is valid (has points)
            guard splat.splatCount > 0 else {
                Self.log.warning("⚠️ Loaded frame has no points - will use cached frame if available")
                isTransitioning = false
                frameReady = false
                transitionStartTime = nil
                return
            }
            
            // STEP 4: Frame is fully loaded - mark as ready
            frameReady = true
            isTransitioning = false
            
            let totalLoadTime = -loadStartTime.timeIntervalSinceNow
            
            Self.log.info("✅ FRAME READY: \(nextURL.lastPathComponent) (\(manager.currentFrameNumber)/\(manager.frameCount)) | Size: \(String(format: "%.2f", fileSizeMB))MB | Reset: \(String(format: "%.3f", resetDuration))s | Read: \(String(format: "%.3f", readDuration))s | Load: \(String(format: "%.3f", totalLoadTime))s")
            transitionStartTime = nil
        } catch {
            Self.log.error("❌ FAILED: \(nextURL.lastPathComponent) - \(error.localizedDescription)")
            // Transition failed - mark as complete but keep using cached frame
            isTransitioning = false
            if let transitionStart = transitionStartTime {
                let transitionDuration = -transitionStart.timeIntervalSinceNow
                let rendersDuringTransition = self.renderCounter - transitionStartRenderNumber
                let currentFrameIndex = manager.currentFrameNumber - 1
                Self.log.info("⚠️ TRANSITION FAILED: Frame \(currentFrameIndex + 1)/\(manager.frameCount) | Duration: \(String(format: "%.3f", transitionDuration))s | Renders during transition: \(rendersDuringTransition) | Current render #\(self.renderCounter)")
            }
            transitionStartTime = nil
        }
    }
    
    /// Cache a successfully rendered frame (gsplay-style)
    private func cacheFrame(renderer: SplatRenderer, frameIndex: Int) {
        // Only cache if renderer has valid data
        guard renderer.splatCount > 0 else {
            Self.log.warning("⚠️ Cannot cache frame - renderer has no points")
            return
        }
        
        cachedRenderer = renderer
        cachedFrameIndex = frameIndex
        Self.log.info("💾 CACHED: Frame \(frameIndex + 1) with \(renderer.splatCount) points")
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

        // Determine which renderer to use
        // Key: Only use new frame if it's READY (fully loaded), otherwise use cached
        let rendererToUse: SplatRenderer?
        let isUsingCached: Bool
        
        // Check if new renderer is ready (fully loaded and frameReady flag is true)
        if let newRenderer = modelRenderer as? SplatRenderer, 
           newRenderer.splatCount > 0,
           frameReady || !isTransitioning {  // Ready if frameReady=true OR not transitioning
            // New renderer is ready - use it
            rendererToUse = newRenderer
            isUsingCached = false
            
            if isTransitioning {
                Self.log.info("🔄 RENDER #\(renderNumber): Using NEW renderer (\(newRenderer.splatCount) points) | Transition: YES (frame ready)")
            } else {
                Self.log.info("✅ RENDER #\(renderNumber): Using ACTIVE renderer (\(newRenderer.splatCount) points) | Transition: NO")
            }
        } else if let cached = cachedRenderer, cached.splatCount > 0 {
            // New frame not ready yet - use cached frame
            rendererToUse = cached
            isUsingCached = true
            if isTransitioning {
                Self.log.info("🔄 RENDER #\(renderNumber): Using CACHED frame (Frame \(self.cachedFrameIndex + 1), \(cached.splatCount) points) | Transition: YES (new frame loading)")
            } else {
                Self.log.info("📦 RENDER #\(renderNumber): Using CACHED frame (Frame \(self.cachedFrameIndex + 1), \(cached.splatCount) points) | Transition: NO")
            }
        } else {
            // No valid renderer - skip rendering
            Self.log.info("⏭️ RENDER #\(renderNumber): SKIP - no valid renderer or empty buffer")
            commandBuffer.present(drawable)
            commandBuffer.commit()
            return
        }
        
        // Check if renderer is valid
        guard let renderer = rendererToUse, renderer.splatCount > 0 else {
            // No valid renderer - skip rendering (gsplay-style: show blank/black)
            Self.log.info("⏭️ RENDER #\(renderNumber): SKIP - no valid renderer or empty buffer")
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
            
            // Log successful render
            Self.log.info("✓ RENDER #\(renderNumber): Completed | Used: \(isUsingCached ? "CACHED" : "ACTIVE") | Points: \(renderer.splatCount)")
            
            // Cache this successfully rendered frame
            if !isUsingCached, let currentRenderer = modelRenderer as? SplatRenderer, currentRenderer === renderer {
                if let manager = sequenceManager {
                    let currentIndex = manager.currentFrameNumber - 1
                    cacheFrame(renderer: renderer, frameIndex: currentIndex)
                } else {
                    // Single frame or non-sequence - cache it anyway
                    cacheFrame(renderer: renderer, frameIndex: 0)
                }
            }
        } catch {
            Self.log.error("❌ RENDER #\(renderNumber): Failed - \(error.localizedDescription)")
            // On render error, try to use cached frame if available
            if let cached = cachedRenderer, cached.splatCount > 0, cached !== renderer {
                Self.log.info("🔄 RENDER #\(renderNumber): Render failed, attempting to use cached frame")
                do {
                    try cached.render(viewports: [viewport],
                                          colorTexture: view.multisampleColorTexture ?? drawable.texture,
                                          colorStoreAction: view.multisampleColorTexture == nil ? .store : .multisampleResolve,
                                          depthTexture: view.depthStencilTexture,
                                          rasterizationRateMap: nil,
                                          renderTargetArrayLength: 0,
                                          to: commandBuffer)
                    Self.log.info("✓ RENDER #\(renderNumber): Cached frame render succeeded")
                } catch {
                    Self.log.error("❌ RENDER #\(renderNumber): Cached frame render also failed: \(error.localizedDescription)")
                }
            }
        }

        commandBuffer.present(drawable)

        commandBuffer.commit()
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        drawableSize = size
    }
}

#endif // os(iOS) || os(macOS)
