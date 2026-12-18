// Process memory measurement shared by the app and the benchmark.
//
// On Apple platforms this reads the physical footprint, the number the
// iOS memory limit (jetsam) is enforced against. On Linux it falls back to
// the resident set size so the package tests can run in CI.

import Foundation

public struct MemoryFootprint: Equatable, Sendable {
    /// Current physical footprint in bytes.
    public var currentBytes: UInt64
    /// Highest footprint since process start in bytes.
    public var peakBytes: UInt64

    public init(currentBytes: UInt64, peakBytes: UInt64) {
        self.currentBytes = currentBytes
        self.peakBytes = peakBytes
    }

    /// Reads the footprint of the current process, or nil if unavailable.
    public static func sample() -> MemoryFootprint? {
        #if canImport(Darwin)
        return sampleDarwin()
        #elseif os(Linux)
        guard let status = try? String(contentsOfFile: "/proc/self/status", encoding: .utf8) else {
            return nil
        }
        func kilobytes(_ key: String) -> UInt64? {
            for line in status.split(separator: "\n") where line.hasPrefix(key) {
                let digits = line.dropFirst(key.count).filter(\.isNumber)
                return UInt64(digits).map { $0 * 1024 }
            }
            return nil
        }
        guard let current = kilobytes("VmRSS:"), let peak = kilobytes("VmHWM:") else { return nil }
        return MemoryFootprint(currentBytes: current, peakBytes: peak)
        #else
        return nil
        #endif
    }
}
