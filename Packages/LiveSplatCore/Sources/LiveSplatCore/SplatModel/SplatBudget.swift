// Splat budget derived from the memory that is actually available.
//
// Decision E11: the increased memory limit is requested but never assumed.
// The peak budget stays below 3 GB and is lowered further when the system
// reports less available memory.

import Foundation
#if os(iOS)
import os
#endif

public struct SplatBudget: Equatable, Sendable {
    /// Hard ceiling for LiveSplat's peak memory (CLAUDE.md: below 3 GB).
    public static let peakCeilingBytes: UInt64 = 2_900 * 1024 * 1024

    /// Training state per splat: parameters (59 fp32 values for SH degree 3),
    /// gradients and two Adam moments, plus some headroom for per-splat
    /// bookkeeping. Refined in M4 from measurements.
    public static let defaultTrainingBytesPerSplat: UInt64 = 59 * 4 * 4 + 64

    /// Memory available to the process when the budget was computed.
    public var availableBytes: UInt64
    /// Memory LiveSplat allows itself for splats.
    public var splatBytes: UInt64
    public var maxSplats: Int

    /// - Parameters:
    ///   - availableBytes: memory the process may still allocate.
    ///   - reservedBytes: memory kept for everything except splats
    ///     (ARKit, camera frames, preview, keyframe cache).
    ///   - safetyFraction: share of the remaining memory that may be used.
    public init(
        availableBytes: UInt64,
        reservedBytes: UInt64 = 900 * 1024 * 1024,
        safetyFraction: Double = 0.8,
        bytesPerSplat: UInt64 = SplatBudget.defaultTrainingBytesPerSplat
    ) {
        precondition(bytesPerSplat > 0)
        precondition((0...1).contains(safetyFraction))
        self.availableBytes = availableBytes
        let usable = min(availableBytes, Self.peakCeilingBytes)
        let afterReserve = usable > reservedBytes ? usable - reservedBytes : 0
        splatBytes = UInt64(Double(afterReserve) * safetyFraction)
        maxSplats = Int(splatBytes / bytesPerSplat)
    }

    /// Budget for the current process, based on `os_proc_available_memory()`
    /// on iOS and physical memory elsewhere.
    public static func current(bytesPerSplat: UInt64 = defaultTrainingBytesPerSplat) -> SplatBudget {
        SplatBudget(availableBytes: availableMemory(), bytesPerSplat: bytesPerSplat)
    }

    public static func availableMemory() -> UInt64 {
        #if os(iOS)
        return UInt64(os_proc_available_memory())
        #else
        return ProcessInfo.processInfo.physicalMemory
        #endif
    }
}
