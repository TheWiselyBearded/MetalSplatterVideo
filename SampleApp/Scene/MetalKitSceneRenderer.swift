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
    
    // Sequence management - DOUBLE BUFFERING (gsplay-style)
    // Two separate renderer instances to eliminate race conditions:
    // - displayRenderer: currently displayed, NEVER modified during render
    // - loadingRenderer: where new frames load into
    // When load completes, we SWAP the references
    private var sequenceManager: SplatSequenceManager?
    private var displayRenderer: SplatRenderer?   // Safe to render - never modified during display
    private var loadingRenderer: SplatRenderer?   // Being loaded into - never rendered during load
    private var displayFrameIndex: Int = -1       // Which frame is in displayRenderer

    // Transition state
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

    // GPU synchronization - track last render command buffer for efficient waiting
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

            // DOUBLE BUFFERING: Create TWO renderer instances
            let display = try await SplatRenderer(device: device,
                                                  colorFormat: metalKitView.colorPixelFormat,
                                                  depthFormat: metalKitView.depthStencilPixelFormat,
                                                  sampleCount: metalKitView.sampleCount,
                                                  maxViewCount: 1,
                                                  maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            let loading = try await SplatRenderer(device: device,
                                                  colorFormat: metalKitView.colorPixelFormat,
                                                  depthFormat: metalKitView.depthStencilPixelFormat,
                                                  sampleCount: metalKitView.sampleCount,
                                                  maxViewCount: 1,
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

            // Register for keyboard navigation
            Task { @MainActor in
                SequenceNavigationManager.shared.setMetalKitRenderer(self)
            }
        case .compressedPlySequence(let directoryURL):
            // Force compressed format - skip detection
            let manager = try SplatSequenceManager(directoryURL: directoryURL, forceCompressedFormat: true)
            self.sequenceManager = manager

            // DOUBLE BUFFERING: Create TWO renderer instances
            let display = try await SplatRenderer(device: device,
                                                  colorFormat: metalKitView.colorPixelFormat,
                                                  depthFormat: metalKitView.depthStencilPixelFormat,
                                                  sampleCount: metalKitView.sampleCount,
                                                  maxViewCount: 1,
                                                  maxSimultaneousRenders: Constants.maxSimultaneousRenders)
            let loading = try await SplatRenderer(device: device,
                                                  colorFormat: metalKitView.colorPixelFormat,
                                                  depthFormat: metalKitView.depthStencilPixelFormat,
                                                  sampleCount: metalKitView.sampleCount,
                                                  maxViewCount: 1,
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
        guard let manager = sequenceManager else { return }

        // DOUBLE BUFFERING: We need the loading renderer
        guard let loading = loadingRenderer else {
            Self.log.error("No loading renderer available")
            return
        }

        // Mark transition as starting
        isTransitioning = true
        transitionStartTime = Date()
        transitionStartRenderNumber = renderCounter

        if forward {
            manager.advanceToNextFrame()
        } else {
            manager.advanceToPreviousFrame()
        }

        guard let nextURL = manager.currentFileURL else {
            Self.log.warning("No URL found for frame")
            isTransitioning = false
            transitionStartTime = nil
            return
        }

        let targetFrameIndex = manager.currentFrameNumber - 1
        Self.log.info("🔄 TRANSITION START: Frame \(targetFrameIndex + 1)/\(manager.frameCount) | Render #\(self.renderCounter) | Display: Frame \(displayFrameIndex + 1)")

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
            // No GPU sync needed here - we're loading into a separate buffer!

            // Reset and pre-allocate the loading buffer
            let resetStartTime = Date()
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

            Self.log.info("✅ FRAME READY: \(nextURL.lastPathComponent) (\(manager.currentFrameNumber)/\(manager.frameCount)) | Size: \(String(format: "%.2f", fileSizeMB))MB | Points: \(loading.splatCount) | Reset: \(String(format: "%.3f", resetDuration))s | Read: \(String(format: "%.3f", readDuration))s | Total: \(String(format: "%.3f", totalLoadTime))s")
            transitionStartTime = nil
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

        // DOUBLE BUFFERING: Always use displayRenderer - it's NEVER modified during render
        // This eliminates all race conditions between render and load
        let renderer: SplatRenderer?
        if let display = displayRenderer, display.splatCount > 0 {
            renderer = display
            if isTransitioning {
                Self.log.info("🔄 RENDER #\(renderNumber): Frame \(displayFrameIndex + 1) (\(display.splatCount) pts) | Loading next frame...")
            } else {
                Self.log.info("✅ RENDER #\(renderNumber): Frame \(displayFrameIndex + 1) (\(display.splatCount) pts)")
            }
        } else if let model = modelRenderer as? SplatRenderer, model.splatCount > 0 {
            // Fallback for non-sequence models
            renderer = model
            Self.log.info("✅ RENDER #\(renderNumber): Single model (\(model.splatCount) pts)")
        } else {
            // No valid renderer - skip
            Self.log.info("⏭️ RENDER #\(renderNumber): SKIP - no valid renderer")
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

            // DOUBLE BUFFERING: Render succeeded - displayRenderer is always safe
            Self.log.info("✓ RENDER #\(renderNumber): Completed | Frame \(displayFrameIndex + 1) | Points: \(renderer.splatCount)")
        } catch {
            Self.log.error("❌ RENDER #\(renderNumber): Failed - \(error.localizedDescription)")
            // With double-buffering, displayRenderer should always be valid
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
