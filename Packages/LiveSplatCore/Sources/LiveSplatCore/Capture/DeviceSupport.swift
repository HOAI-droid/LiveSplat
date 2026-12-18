// Runtime checks for the hardware LiveSplat needs.
//
// LiDAR cannot be declared as a requirement in the App Store
// (docs/APP-STORE.md), so the app checks at runtime and explains the
// situation on devices without it until F1 (no LiDAR) is done.

import Foundation
#if canImport(ARKit) && os(iOS)
import ARKit
#endif

public enum DeviceSupport {
    public enum Status: Equatable, Sendable {
        /// World tracking and LiDAR scene depth are available.
        case supported
        /// ARKit world tracking is missing (should not happen thanks to
        /// UIRequiredDeviceCapabilities = arkit).
        case noWorldTracking
        /// No LiDAR: scene depth is unavailable. Phase 1 cannot scan.
        case noLiDAR
        /// Not running on an iPhone/iPad (e.g. the macOS target).
        case unsupportedPlatform
    }

    public static func check() -> Status {
        #if canImport(ARKit) && os(iOS)
        guard ARWorldTrackingConfiguration.isSupported else { return .noWorldTracking }
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else { return .noLiDAR }
        return .supported
        #else
        return .unsupportedPlatform
        #endif
    }
}
