import Foundation

/// Runs `body(i)` for 0..<count on all cores and collects the results in order.
func parallelMap<T>(_ count: Int, _ body: @escaping @Sendable (Int) -> T) -> [T] {
    guard count > 0 else { return [] }
    let slots = Slots<T>(count: count)
    let work: @Sendable (Int) -> Void = { i in slots[i] = drainingPool { body(i) } }
    DispatchQueue.concurrentPerform(iterations: count, execute: work)
    return slots.values.map { $0! }
}

/// Splits 0..<count into at most `parts` contiguous ranges.
func chunks(_ count: Int, parts: Int = max(1, ProcessInfo.processInfo.activeProcessorCount)) -> [Range<Int>] {
    let n = max(1, min(parts, count))
    return (0..<n).map { (count * $0 / n)..<(count * ($0 + 1) / n) }
}
