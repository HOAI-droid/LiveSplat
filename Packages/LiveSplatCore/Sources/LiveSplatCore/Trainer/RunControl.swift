// Lets the thread that trains wait and stop. Platform independent.

import Foundation

/// The training waits while the app is in the background, where iOS refuses
/// GPU work, and while someone moves through the model, so that the picture
/// stays smooth (E89).
public final class RunControl: @unchecked Sendable {
    private let condition = NSCondition()
    private var paused = false
    private var stopped = false
    private var heldUntil = 0.0
    private let onHold: @Sendable (Bool) -> Void

    /// `onHold` hears when waiting for someone who looks around begins and ends.
    public init(onHold: @escaping @Sendable (Bool) -> Void = { _ in }) { self.onHold = onHold }

    public func setPaused(_ value: Bool) {
        condition.withLock { paused = value; condition.broadcast() }
    }

    public func stop() {
        condition.withLock { stopped = true; condition.broadcast() }
    }

    /// Keeps the training waiting for so many seconds from now; stopping ends that.
    public func hold(_ seconds: Double = 0.4) {
        condition.withLock { heldUntil = max(heldUntil, Self.now + seconds) }
    }

    /// Blocks while paused or held; false once stopped.
    @discardableResult
    public func proceed() -> Bool {
        var held = false
        defer { if held { onHold(false) } }
        while true {
            condition.lock()
            if stopped {
                condition.unlock()
                return false
            }
            if paused {
                condition.wait()
                condition.unlock()
                continue
            }
            let rest = heldUntil - Self.now
            guard rest > 0 else {
                condition.unlock()
                return true
            }
            if held { _ = condition.wait(until: Date(timeIntervalSinceNow: rest)) }
            condition.unlock()
            if !held {
                held = true
                onHold(true)
            }
        }
    }

    /// Unlike the date it never jumps.
    private static var now: Double { ProcessInfo.processInfo.systemUptime }
}
