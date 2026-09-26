import Darwin
import Foundation

/// Optional explicit-benchmark diagnostics. Uses public process/task accounting;
/// neural and client ledgers overlap differently on macOS/iOS and are not added.
final class GraniteMemoryLog: @unchecked Sendable {
    private let lock = NSLock()
    private let file: FileHandle
    private let start = ProcessInfo.processInfo.systemUptime
    private var phase = "created"

    init(path: String) throws {
        _ = FileManager.default.createFile(atPath: path, contents: nil)
        file = try FileHandle(forWritingTo: URL(fileURLWithPath: path))
    }

    static func snapshot() -> [String: UInt64] {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return ["task_info_error": UInt64(status)] }
        var values: [String: UInt64] = [
            "client_footprint": info.phys_footprint,
            "resident": info.resident_size,
            "internal": info.internal,
            "compressed": info.compressed,
            "external": info.external,
            "client_lifetime_peak": UInt64(max(0, info.ledger_phys_footprint_peak)),
            "neural_footprint": UInt64(max(0, info.ledger_tag_neural_footprint)),
            "neural_footprint_compressed": UInt64(max(0, info.ledger_tag_neural_footprint_compressed)),
            "neural_nofootprint": UInt64(max(0, info.ledger_tag_neural_nofootprint)),
            "neural_nofootprint_compressed": UInt64(max(0, info.ledger_tag_neural_nofootprint_compressed)),
            "neural_nofootprint_total": UInt64(max(0, info.ledger_tag_neural_nofootprint_total)),
            "neural_nofootprint_peak": UInt64(max(0, info.ledger_tag_neural_nofootprint_peak))
        ]
        var usage = rusage_info_v6()
        let result = withUnsafeMutablePointer(to: &usage) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
                proc_pid_rusage(getpid(), RUSAGE_INFO_V6, $0)
            }
        }
        if result == 0 {
            values["rusage_neural_footprint"] = usage.ri_neural_footprint
            values["rusage_neural_lifetime_peak"] = usage.ri_lifetime_max_neural_footprint
        }
        return values
    }

    func record(_ event: String? = nil) {
        lock.lock()
        defer { lock.unlock() }
        if let event { phase = event }
        let row: [String: Any] = ["seconds": ProcessInfo.processInfo.systemUptime - start,
                                  "event": event ?? "sample", "phase": phase,
                                  "bytes": Self.snapshot()]
        do {
            var data = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys])
            data.append(10)
            try file.write(contentsOf: data)
        } catch {
            // Diagnostics must not silently disappear or invalidate results.
            FileHandle.standardError.write(Data("Memory log failed: \(error)\n".utf8))
            exit(1)
        }
    }
}
