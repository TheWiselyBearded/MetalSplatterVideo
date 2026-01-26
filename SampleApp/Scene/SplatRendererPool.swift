import Foundation
import Metal
import MetalSplatter
import os

/// Actor-based pool of reusable SplatRenderer objects.
/// Eliminates per-frame allocation overhead (~36MB per renderer) for video playback.
///
/// Usage:
/// 1. Call `acquire()` to get a renderer from the pool (or create new if pool empty)
/// 2. Use the renderer to load and render a frame
/// 3. Call `release()` when the frame is evicted from cache to return it to the pool
///
/// The pool maintains a maximum size to bound memory usage.
actor SplatRendererPool {
    private static let log = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "MetalSplatter",
        category: "SplatRendererPool"
    )

    // Configuration for creating new renderers
    private let device: MTLDevice
    private let colorFormat: MTLPixelFormat
    private let depthFormat: MTLPixelFormat
    private let sampleCount: Int
    private let maxViewCount: Int
    private let maxSimultaneousRenders: Int

    // Pool state
    private var available: [SplatRenderer] = []
    private var inUseCount: Int = 0
    private let maxPoolSize: Int

    /// Initialize the pool with renderer configuration.
    /// - Parameters:
    ///   - device: Metal device for buffer allocation
    ///   - colorFormat: Pixel format for color attachments
    ///   - depthFormat: Pixel format for depth attachments
    ///   - sampleCount: MSAA sample count
    ///   - maxViewCount: Maximum number of views (stereo rendering)
    ///   - maxSimultaneousRenders: Triple-buffering count
    ///   - maxPoolSize: Maximum renderers to keep in pool (memory budget)
    init(device: MTLDevice,
         colorFormat: MTLPixelFormat,
         depthFormat: MTLPixelFormat,
         sampleCount: Int,
         maxViewCount: Int,
         maxSimultaneousRenders: Int,
         maxPoolSize: Int = 10) {
        self.device = device
        self.colorFormat = colorFormat
        self.depthFormat = depthFormat
        self.sampleCount = sampleCount
        self.maxViewCount = maxViewCount
        self.maxSimultaneousRenders = maxSimultaneousRenders
        self.maxPoolSize = maxPoolSize
    }

    /// Acquire a renderer from the pool.
    /// Returns an existing renderer if available, otherwise creates a new one.
    /// The renderer is reset and ready for use.
    func acquire() throws -> SplatRenderer {
        if let renderer = available.popLast() {
            renderer.reset()
            inUseCount += 1
            Self.log.debug("📦 Acquired renderer from pool | Available: \(self.available.count), In use: \(self.inUseCount)")
            return renderer
        }

        // Create new renderer
        let renderer = try SplatRenderer(
            device: device,
            colorFormat: colorFormat,
            depthFormat: depthFormat,
            sampleCount: sampleCount,
            maxViewCount: maxViewCount,
            maxSimultaneousRenders: maxSimultaneousRenders
        )
        inUseCount += 1
        Self.log.info("🆕 Created new renderer (pool empty) | In use: \(self.inUseCount)")
        return renderer
    }

    /// Release a renderer back to the pool for reuse.
    /// If the pool is at capacity, the renderer is discarded.
    func release(_ renderer: SplatRenderer) {
        inUseCount = max(0, inUseCount - 1)

        if available.count < maxPoolSize {
            renderer.reset()
            available.append(renderer)
            Self.log.debug("♻️ Returned renderer to pool | Available: \(self.available.count), In use: \(self.inUseCount)")
        } else {
            Self.log.debug("🗑️ Pool full, discarding renderer | Max: \(self.maxPoolSize)")
            // Let it be deallocated
        }
    }

    /// Pre-warm the pool by creating renderers upfront.
    /// Call this during initialization to avoid allocation during playback.
    /// - Parameter count: Number of renderers to pre-create
    func prewarm(count: Int) throws {
        let targetCount = min(count, maxPoolSize)
        let toCreate = targetCount - available.count

        guard toCreate > 0 else {
            Self.log.debug("Pool already has \(self.available.count) renderers, no prewarming needed")
            return
        }

        Self.log.info("🔥 Prewarming pool with \(toCreate) renderers...")
        let startTime = Date()

        for i in 0..<toCreate {
            let renderer = try SplatRenderer(
                device: device,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                sampleCount: sampleCount,
                maxViewCount: maxViewCount,
                maxSimultaneousRenders: maxSimultaneousRenders
            )
            available.append(renderer)
            Self.log.debug("Prewarmed renderer \(i + 1)/\(toCreate)")
        }

        let duration = -startTime.timeIntervalSinceNow
        Self.log.info("✅ Pool prewarmed with \(toCreate) renderers in \(String(format: "%.2f", duration))s")
    }

    /// Get current pool statistics.
    var stats: (available: Int, inUse: Int, maxSize: Int) {
        (available.count, inUseCount, maxPoolSize)
    }

    /// Clear all pooled renderers (for cleanup).
    func clear() {
        available.removeAll()
        inUseCount = 0
        Self.log.info("🧹 Pool cleared")
    }
}
