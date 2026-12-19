// Shortens the exposure chosen by the automatic metering before it is locked
// (E58): for splat training a noisier frame is better than a blurred one, so
// a long exposure is traded for a higher ISO at the same brightness. When the
// ISO ceiling is reached the exposure stays as short as the ceiling allows;
// the frame is never made darker.

public struct ExposureLimit: Sendable, Equatable {
    /// Longest exposure kept as is, in seconds.
    public var maxDuration: Double = 1.0 / 120

    public init(maxDuration: Double = 1.0 / 120) {
        self.maxDuration = maxDuration
    }

    /// The exposure to lock, given the metered one and the camera's range.
    /// Returns nil when the metered exposure can stay unchanged.
    public func adjusted(duration: Double, iso: Float, minISO: Float, maxISO: Float,
                         minDuration: Double) -> (duration: Double, iso: Float)? {
        guard duration > maxDuration, iso > 0, maxISO > iso else { return nil }
        let target = max(maxDuration, minDuration)
        // Brightness is proportional to duration × ISO.
        let neededISO = Double(iso) * duration / target
        if neededISO <= Double(maxISO) {
            return (target, max(minISO, Float(neededISO)))
        }
        let shortest = duration * Double(iso) / Double(maxISO)
        return (shortest, maxISO)
    }
}
