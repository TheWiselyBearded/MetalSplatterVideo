import Foundation
import MetalSplatter
import os

/// Actor-based keyframe cache for thread-safe async access.
/// Eliminates NSLock usage in async contexts which causes thread pool starvation.
actor KeyframeCache {
    private static let log = Logger(subsystem: Bundle.main.bundleIdentifier ?? "MetalSplatter", category: "KeyframeCache")

    private var cache: [Int: SplatRenderer] = [:]
    private var lru: [Int] = []  // LRU order: oldest first
    private let maxSize: Int

    // PARALLEL PREFETCH QUEUE - allows controlled concurrent loading
    // Still prevents unbounded task spawning (the key fix for 672% CPU spike)
    private var prefetchQueue: [Int] = []
    private var loadingFrames: Set<Int> = []  // Frames currently being loaded
    private let maxConcurrentLoads = 2  // Allow 2 frames to load in parallel
    private let maxQueueSize = 8  // Backpressure: don't queue more than this

    // Render state - updated atomically, read by sync render loop
    private var _currentIndex: Int = 0
    private var _nextIndex: Int = 0
    private var _interpolationFactor: Float = 0.0

    init(maxSize: Int = 8) {  // Increased from 4 to 8 for better buffering
        self.maxSize = maxSize
    }

    // MARK: - Cache Operations

    /// Get a renderer from the cache
    func get(_ index: Int) -> SplatRenderer? {
        return cache[index]
    }

    /// Check if a frame is cached
    func contains(_ index: Int) -> Bool {
        return cache[index] != nil
    }

    /// Add a renderer to the cache, evicting oldest if needed.
    /// Returns any evicted renderer so caller can return it to the pool.
    @discardableResult
    func set(_ index: Int, renderer: SplatRenderer) -> SplatRenderer? {
        var evictedRenderer: SplatRenderer? = nil

        // Evict if cache is full and this is a new entry
        if cache.count >= maxSize && cache[index] == nil {
            evictedRenderer = evictOldest(protecting: Set([_currentIndex, _nextIndex]))
        }

        // Update LRU: move to end (most recently used)
        lru.removeAll { $0 == index }
        lru.append(index)

        // Add to cache
        cache[index] = renderer

        Self.log.info("✅ Cached keyframe \(index) (\(renderer.splatCount) points) | Cache size: \(self.cache.count)/\(self.maxSize)")

        return evictedRenderer
    }

    /// Touch a cache entry to mark it as recently used
    func touch(_ index: Int) {
        guard cache[index] != nil else { return }
        lru.removeAll { $0 == index }
        lru.append(index)
    }

    /// Get all cached frame indices
    func cachedKeys() -> [Int] {
        return Array(cache.keys)
    }

    /// Get cache count
    var count: Int {
        return cache.count
    }

    /// Clear all cached keyframes.
    /// Returns all cached renderers so they can be returned to the pool.
    func clear() -> [SplatRenderer] {
        let renderers = Array(cache.values)
        cache.removeAll()
        lru.removeAll()
        prefetchQueue.removeAll()
        loadingFrames.removeAll()
        _currentIndex = 0
        _nextIndex = 0
        _interpolationFactor = 0.0
        Self.log.info("🗑️ Cache cleared, returning \(renderers.count) renderers")
        return renderers
    }

    // MARK: - Serial Prefetch Queue Management
    // This replaces the old unbounded Task.detached spawning with a controlled queue

    /// Request a frame to be prefetched. Returns true if added to queue.
    /// Non-blocking: just adds to queue, doesn't start loading.
    func requestPrefetch(_ frameIndex: Int) -> Bool {
        // Skip if already cached
        if cache[frameIndex] != nil { return false }

        // Skip if already being loaded
        if loadingFrames.contains(frameIndex) { return false }

        // Skip if already in queue
        if prefetchQueue.contains(frameIndex) { return false }

        // Skip if queue is full (BACKPRESSURE)
        if prefetchQueue.count >= maxQueueSize { return false }

        prefetchQueue.append(frameIndex)
        Self.log.debug("📥 Queued frame \(frameIndex) for prefetch | Queue size: \(self.prefetchQueue.count)")
        return true
    }

    /// Get next frame to load. Returns nil if queue empty or at max concurrent loads.
    /// Adds frame to loadingFrames set - caller MUST call finishLoading(frameIndex:) when done.
    func getNextPrefetch() -> Int? {
        // Check if we can start another load (allow up to maxConcurrentLoads)
        guard loadingFrames.count < maxConcurrentLoads, !prefetchQueue.isEmpty else { return nil }

        // Double-check the frame isn't already cached or being loaded
        while !prefetchQueue.isEmpty {
            let frameIndex = prefetchQueue.removeFirst()
            if cache[frameIndex] == nil && !loadingFrames.contains(frameIndex) {
                loadingFrames.insert(frameIndex)
                Self.log.debug("🔄 Started loading frame \(frameIndex) | Loading: \(self.loadingFrames.count)/\(self.maxConcurrentLoads)")
                return frameIndex
            }
        }
        return nil
    }

    /// Mark a frame load as complete. Must be called after getNextPrefetch().
    func finishLoading(frameIndex: Int) {
        loadingFrames.remove(frameIndex)
        Self.log.debug("✅ Finished loading frame \(frameIndex) | Loading: \(self.loadingFrames.count)/\(self.maxConcurrentLoads)")
    }

    /// Check if we have enough frames buffered ahead of currentFrame.
    /// Used for backpressure - stop requesting if buffer is full.
    func hasEnoughBuffer(currentFrame: Int, frameCount: Int, bufferSize: Int = 3) -> Bool {
        var count = 0
        for i in 1...bufferSize {
            let frameIndex = (currentFrame + i) % frameCount
            if cache[frameIndex] != nil {
                count += 1
            }
        }
        return count >= bufferSize
    }

    /// Get current queue size (for debugging)
    var queueSize: Int { prefetchQueue.count }

    // MARK: - Batched State Queries

    /// Get all state needed for interpolation in a single actor call (reduces async overhead)
    func getInterpolationState(lowerFrame: Int, upperFrame: Int, currentIndex: Int) -> InterpolationState {
        return InterpolationState(
            lowerCached: cache[lowerFrame] != nil,
            upperCached: cache[upperFrame] != nil,
            currentRenderer: cache[currentIndex],
            lowerRenderer: cache[lowerFrame],
            upperRenderer: cache[upperFrame],
            cachedKeys: Array(cache.keys)
        )
    }

    // MARK: - Render State Management

    /// Update render state and return snapshot for the render loop
    func updateRenderState(currentIndex: Int, nextIndex: Int, interpolationFactor: Float) -> RenderSnapshot {
        _currentIndex = currentIndex
        _nextIndex = nextIndex
        _interpolationFactor = interpolationFactor

        return RenderSnapshot(
            currentRenderer: cache[currentIndex],
            nextRenderer: cache[nextIndex],
            currentIndex: currentIndex,
            nextIndex: nextIndex,
            interpolationFactor: interpolationFactor
        )
    }

    /// Get current render state snapshot
    func getRenderSnapshot() -> RenderSnapshot {
        return RenderSnapshot(
            currentRenderer: cache[_currentIndex],
            nextRenderer: cache[_nextIndex],
            currentIndex: _currentIndex,
            nextIndex: _nextIndex,
            interpolationFactor: _interpolationFactor
        )
    }

    /// Get current render indices (for protection during eviction)
    var currentIndex: Int { _currentIndex }
    var nextIndex: Int { _nextIndex }

    // MARK: - Private Helpers

    /// Evict the oldest unprotected frame from the cache.
    /// Returns the evicted renderer so it can be returned to the pool.
    private func evictOldest(protecting protectedIndices: Set<Int>) -> SplatRenderer? {
        guard !lru.isEmpty else { return nil }

        // Find oldest unprotected frame
        for (i, frameIndex) in lru.enumerated() {
            if !protectedIndices.contains(frameIndex) {
                lru.remove(at: i)
                let evicted = cache.removeValue(forKey: frameIndex)
                Self.log.info("🗑️ Evicted keyframe \(frameIndex) from cache | Cache size: \(self.cache.count)/\(self.maxSize)")
                return evicted
            }
        }

        // If all frames are protected, evict the oldest anyway
        let oldestIndex = lru.removeFirst()
        let evicted = cache.removeValue(forKey: oldestIndex)
        Self.log.warning("⚠️ Force-evicted protected keyframe \(oldestIndex)")
        return evicted
    }
}

// MARK: - Render Snapshot

/// Snapshot of render state for the synchronous render loop.
/// This is a value type that can be safely copied to the render thread.
struct RenderSnapshot: @unchecked Sendable {
    var currentRenderer: SplatRenderer?
    var nextRenderer: SplatRenderer?
    var currentIndex: Int = 0
    var nextIndex: Int = 0
    var interpolationFactor: Float = 0.0

    /// Check if interpolation should be enabled
    var shouldInterpolate: Bool {
        return nextRenderer != nil && nextIndex != currentIndex
    }
}

// MARK: - Interpolation State

/// Batched state for interpolation queries (reduces actor call overhead)
struct InterpolationState: @unchecked Sendable {
    let lowerCached: Bool
    let upperCached: Bool
    let currentRenderer: SplatRenderer?
    let lowerRenderer: SplatRenderer?
    let upperRenderer: SplatRenderer?
    let cachedKeys: [Int]
}
