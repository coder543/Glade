import Darwin
import Foundation

/// Explicit benchmark accounting. On macOS ANE allocations can be charged to
/// the neural no-footprint ledger instead of the client's physical footprint.
enum MemoryMetrics {
    static func snapshot() -> [String: UInt64] {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { p in
            p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return ["task_info_error": UInt64(status)] }
        let neural = UInt64(max(0, info.ledger_tag_neural_nofootprint_total))
        let graphics = UInt64(max(0, info.ledger_tag_graphics_nofootprint))
            + UInt64(max(0, info.ledger_tag_graphics_nofootprint_compressed))
        return [
            "client_footprint": info.phys_footprint,
            "resident": info.resident_size,
            "compressed": info.compressed,
            "neural_footprint": UInt64(max(0, info.ledger_tag_neural_footprint)),
            "neural_nofootprint_total": neural,
            "graphics_footprint": UInt64(max(0, info.ledger_tag_graphics_footprint)),
            "graphics_nofootprint_total": graphics,
            // Sum simultaneous, nonoverlapping current ledgers, not unrelated
            // lifetime peaks. This still excludes unattributed system memory.
            "client_plus_neural_nofootprint": info.phys_footprint + neural,
            "client_plus_accelerator_nofootprint": info.phys_footprint + neural + graphics
        ]
    }
}
