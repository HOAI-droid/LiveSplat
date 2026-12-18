// Darwin part of MemoryFootprint, in its own file on purpose: the file must
// not import Foundation, otherwise `@preconcurrency` does not cover the
// global `mach_task_self_` and Swift 6 rejects the reference.

#if canImport(Darwin)
@preconcurrency import Darwin

extension MemoryFootprint {
    static func sampleDarwin() -> MemoryFootprint? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return MemoryFootprint(
            currentBytes: info.phys_footprint,
            peakBytes: UInt64(info.ledger_phys_footprint_peak)
        )
    }
}
#endif
