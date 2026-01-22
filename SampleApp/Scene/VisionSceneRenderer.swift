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
    
    // Sequence management - DOUBLE BUFFERING (gsplay-style)
    // Two separate renderer instances to eliminate race conditions:
    // - displayRenderer: currently displayed, NEVER modified during render
    // - loadingRenderer: where new frames load into
    // When load completes, we SWAP the references
    private var sequenceManager: SplatSequenceManager?
    private var displayRenderer: SplatRenderer?   // Safe to render - never modified during display
    private var loadingRenderer: SplatRenderer?   // Being loaded into - never rendered during load
    private var displayFrameIndex: Int = -1       // Which frame is in displayRenderer
    private var isNavigating = false

    // Transition state
    private var isTransitioning = false
    private var transitionStartTime: Date?

    // Render tracking for debugging
    private var renderCounter: UInt64 = 0
    private var transitionStartRenderNumber: UInt64 = 0

    // Frame readiness tracking
    private var frameReady = false  // True when current frame is fully loaded and ready to render

    // Frame ready callback (Phase 2 optimization - eliminates polling)
    var onFrameReady: (() -> Void)?

    // Frame update synchronization (non-blocking, async-safe)
    private var isUpdating = false
    private let updateQueue = DispatchQueue(label: "com.metalsplatter.frameUpdate", qos: .userInitiated)
    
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

            // DOUBLE BUFFERING: Create TWO renderer instances
            let display = try SplatRenderer(device: device,
                                           colorFormat: layerRenderer.configuration.colorFormat,
                                           depthFormat: layerRenderer.configuration.depthFormat,
                                           sampleCount: 1,
                                           maxViewCount: layerRenderer.properties.viewCount,
                                           maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            let loading = try SplatRenderer(device: device,
                                           colorFormat: layerRenderer.configuration.colorFormat,
                                           depthFormat: layerRenderer.configuration.depthFormat,
                                           sampleCount: 1,
                                           maxViewCount: layerRenderer.properties.viewCount,
                                           maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            self.displayRenderer = display
            self.loadingRenderer = loading

            // Load the first frame into display renderer
            if let firstURL = manager.currentFileURL {
                try await display.read(from: firstURL)
                displayFrameIndex = 0
                frameReady = true
                modelRenderer = display
            }

            // Register for navigation and show control window
            await MainActor.run {
                SequenceNavigationManager.shared.setVisionRenderer(self)
                SequenceNavigationManager.shared.shouldShowControls = true
            }
        case .compressedPlySequence(let directoryURL):
            // Force compressed format - skip detection
            let manager = try SplatSequenceManager(directoryURL: directoryURL, forceCompressedFormat: true)
            self.sequenceManager = manager

            // DOUBLE BUFFERING: Create TWO renderer instances
            // displayRenderer: currently displayed, never modified during render
            // loadingRenderer: where new frames load into
            let display = try SplatRenderer(device: device,
                                           colorFormat: layerRenderer.configuration.colorFormat,
                                           depthFormat: layerRenderer.configuration.depthFormat,
                                           sampleCount: 1,
                                           maxViewCount: layerRenderer.properties.viewCount,
                                           maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            let loading = try SplatRenderer(device: device,
                                           colorFormat: layerRenderer.configuration.colorFormat,
                                           depthFormat: layerRenderer.configuration.depthFormat,
                                           sampleCount: 1,
                                           maxViewCount: layerRenderer.properties.viewCount,
                                           maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            self.displayRenderer = display
            self.loadingRenderer = loading

            // Load the first frame into display renderer
            if let firstURL = manager.currentFileURL {
                try await display.read(from: firstURL)
                displayFrameIndex = 0
                frameReady = true
                modelRenderer = display
            }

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
        displayRenderer = nil
        loadingRenderer = nil
        displayFrameIndex = -1
        isTransitioning = false
        transitionStartTime = nil
        frameReady = false
    }
    
    /// Wait for GPU to finish with current display buffer before swapping
    /// OPTIMIZED: Tracks specific command buffer instead of draining all semaphores
    private func waitForAllGPUWorkToComplete() async {
        let syncStartTime = Date()

        await withCheckedContinuation { continuation in
            gpuSyncQueue.async {
                // Get the last render command buffer
                self.commandBufferLock.lock()
                let bufferToWait = self.lastRenderCommandBuffer
                self.commandBufferLock.unlock()

                if let buffer = bufferToWait {
                    // Wait for specific command buffer to complete
                    // This is MUCH faster than draining all semaphores
                    buffer.waitUntilCompleted()
                    let syncDuration = -syncStartTime.timeIntervalSinceNow
                    Self.log.info("✅ GPU sync: Buffer wait completed in \(String(format: "%.1f", syncDuration * 1000))ms")
                } else {
                    // Fallback: No tracked buffer, use conservative semaphore approach
                    Self.log.warning("⚠️ GPU sync: No tracked buffer, using semaphore fallback")
                    var acquired = 0
                    for _ in 0..<Constants.maxSimultaneousRenders {
                        let result = self.inFlightSemaphore.wait(timeout: .now() + 2.0)
                        if result == .success {
                            acquired += 1
                        }
                    }
                    for _ in 0..<acquired {
                        self.inFlightSemaphore.signal()
                    }
                    // Reduced safety margin since double-buffering protects us
                    Thread.sleep(forTimeInterval: 0.05)
                    let syncDuration = -syncStartTime.timeIntervalSinceNow
                    Self.log.info("⚠️ GPU sync: Semaphore fallback completed in \(String(format: "%.1f", syncDuration * 1000))ms")
                }
                continuation.resume()
            }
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

        // DOUBLE BUFFERING: We need both renderers
        guard let loading = loadingRenderer else {
            Self.log.error("No loading renderer available")
            return
        }

        isNavigating = true
        defer { isNavigating = false }

        let navigationStartTime = Date()

        // Advance frame index
        if forward {
            manager.advanceToNextFrame()
        } else {
            manager.advanceToPreviousFrame()
        }

        guard let nextURL = manager.currentFileURL else {
            Self.log.warning("No URL found for frame")
            return
        }

        let targetFrameIndex = manager.currentFrameNumber - 1

        // Mark transition as starting
        isTransitioning = true
        transitionStartTime = Date()
        transitionStartRenderNumber = renderCounter
        Self.log.info("🔄 TRANSITION START: Frame \(targetFrameIndex + 1)/\(manager.frameCount) | Render #\(self.renderCounter) | Display: Frame \(self.displayFrameIndex + 1)")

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
            transitionStartTime = nil
            return
        }

        defer {
            updateQueue.async {
                self.isUpdating = false
            }
        }

        let loadStartTime = Date()

        do {
            // Get file size for logging
            let fileAttributes = try? FileManager.default.attributesOfItem(atPath: nextURL.path)
            let fileSize = (fileAttributes?[.size] as? Int64) ?? 0
            let fileSizeMB = Double(fileSize) / (1024.0 * 1024.0)

            // DOUBLE BUFFERING: Load into loadingRenderer (NOT displayRenderer)
            // This is safe because displayRenderer is never modified during render
            // No GPU sync needed - we're loading into a separate buffer!

            // Reset and pre-allocate the loading buffer
            let resetStartTime = Date()
            // Use display renderer's count as estimate if available
            let estimatedPointCount = displayRenderer?.splatCount ?? 2_000_000
            loading.resetAndPrepareForNewFrame(expectedPointCount: max(estimatedPointCount * 2, 2_000_000))
            let resetDuration = -resetStartTime.timeIntervalSinceNow

            let readStartTime = Date()
            try await loading.read(from: nextURL)
            let readDuration = -readStartTime.timeIntervalSinceNow

            // Check if loaded frame is valid
            guard loading.splatCount > 0 else {
                Self.log.warning("⚠️ Loaded frame has no points - keeping current display frame")
                isTransitioning = false
                transitionStartTime = nil
                return
            }

            // DOUBLE BUFFERING: SWAP the renderers
            // Now we need to wait for GPU to finish with displayRenderer before swapping
            Self.log.info("⏳ Waiting for GPU before swap...")
            await waitForAllGPUWorkToComplete()

            // ATOMIC SWAP: loadingRenderer becomes displayRenderer
            let oldDisplay = displayRenderer
            displayRenderer = loading
            loadingRenderer = oldDisplay
            displayFrameIndex = targetFrameIndex
            modelRenderer = displayRenderer  // Update the render reference

            // Frame is now ready
            frameReady = true
            isTransitioning = false

            let totalLoadTime = -loadStartTime.timeIntervalSinceNow
            let totalNavTime = -navigationStartTime.timeIntervalSinceNow

            Self.log.info("✅ FRAME READY: \(nextURL.lastPathComponent) (\(manager.currentFrameNumber)/\(manager.frameCount)) | Size: \(String(format: "%.2f", fileSizeMB))MB | Points: \(loading.splatCount) | Reset: \(String(format: "%.3f", resetDuration))s | Read: \(String(format: "%.3f", readDuration))s | Total: \(String(format: "%.3f", totalLoadTime))s | Nav: \(String(format: "%.3f", totalNavTime))s")
            transitionStartTime = nil

            // Notify listeners that frame is ready (Phase 2 optimization)
            onFrameReady?()
        } catch {
            Self.log.error("❌ FAILED: \(nextURL.lastPathComponent) - \(error.localizedDescription)")
            // Load failed - keep using current display renderer
            isTransitioning = false
            if let transitionStart = transitionStartTime {
                let transitionDuration = -transitionStart.timeIntervalSinceNow
                let rendersDuringTransition = self.renderCounter - transitionStartRenderNumber
                Self.log.info("⚠️ TRANSITION FAILED: Frame \(targetFrameIndex + 1)/\(manager.frameCount) | Duration: \(String(format: "%.3f", transitionDuration))s | Renders during transition: \(rendersDuringTransition)")
            }
            transitionStartTime = nil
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

        // DOUBLE BUFFERING: Always use displayRenderer - it's NEVER modified during render
        // This eliminates all race conditions between render and load
        let renderer: SplatRenderer?
        if let display = displayRenderer, display.splatCount > 0 {
            renderer = display
            if isTransitioning {
                Self.log.info("🔄 RENDER #\(renderNumber): Frame \(self.displayFrameIndex + 1) (\(display.splatCount) pts) | Loading next frame...")
            } else {
                Self.log.info("✅ RENDER #\(renderNumber): Frame \(self.displayFrameIndex + 1) (\(display.splatCount) pts)")
            }
        } else if let model = modelRenderer as? SplatRenderer, model.splatCount > 0 {
            // Fallback for non-sequence models
            renderer = model
            Self.log.info("✅ RENDER #\(renderNumber): Single model (\(model.splatCount) pts)")
        } else {
            // No valid renderer - skip
            Self.log.info("⏭️ RENDER #\(renderNumber): SKIP - no valid renderer")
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
            
            // DOUBLE BUFFERING: Render succeeded - displayRenderer is always safe
            Self.log.info("✓ RENDER #\(renderNumber): Completed | Frame \(self.displayFrameIndex + 1) | Points: \(renderer.splatCount)")
        } catch {
            Self.log.error("❌ RENDER #\(renderNumber): Failed - \(error.localizedDescription)")
            // With double-buffering, displayRenderer should always be valid
            // If render fails, it's likely a GPU/Metal error, not a data race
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

