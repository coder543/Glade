import AVFoundation
import CoreAI
import CryptoKit
import Darwin
import Foundation
import Observation
import os
import STTCoreAI
import SwiftUI
import Synchronization

@MainActor @Observable private final class BenchmarkDisplay {
    var text = "Waiting for --run-granite-benchmark."
    func update(_ value: String) { text = value }
}

/// Explicit hardware benchmark, separate from Lexeme and routine XCTest runs.
@main struct GraniteBenchmarkApp: App {
    @Environment(\.scenePhase) private var scenePhase
    @State private var display = BenchmarkDisplay()
    @State private var hasStarted = false

    var body: some Scene {
        WindowGroup {
            ScrollView {
                Text(display.text).font(.system(.body, design: .monospaced))
                    .textSelection(.enabled).padding()
            }
            .onChange(of: scenePhase, initial: true) { _, phase in
                DeviceBenchmark.recordLifecycle(phase)
            }
            .task {
                guard !hasStarted, ProcessInfo.processInfo.arguments.contains("--run-granite-benchmark") else { return }
                hasStarted = true
                display.text = "Preparing Granite…"
                let screenSleep = ScreenSleepService()
                screenSleep.setScreenSleepDisabled(true)
                defer { screenSleep.setScreenSleepDisabled(false) }
                let display = display
                var exitCode: Int32 = 0
                do {
                    let result = try await Task.detached {
                        try await DeviceBenchmark.run { await display.update($0) }
                    }.value
                    display.text = result
                } catch {
                    display.text = error.localizedDescription
                    let output = DeviceBenchmark.option("--output") ?? "benchmark-result.json"
                    try? DeviceBenchmark.write(["error": display.text], to: URL.documentsDirectory.appendingPathComponent(output + ".error.json"))
                    print("Granite benchmark failed: \(display.text)")
                    exitCode = 1
                }
                screenSleep.setScreenSleepDisabled(false)
                if ProcessInfo.processInfo.arguments.contains("--exit-after-run") {
                    try? await Task.sleep(for: .seconds(2))
                    exit(exitCode)
                }
            }
        }
    }
}

/// Retains the prepared runtime between benchmark repetitions, while the public
/// recording API owns normal chunking, capacity retries, file reads and VAD.
private actor BenchmarkRuntime: GraniteTranscribing {
    struct Segment: Sendable {
        let transcript: GraniteTranscript
        let start: Int64
        let end: Int64
        var json: [String: Any] {
            ["text": transcript.text, "draft": transcript.draft, "token_ids": transcript.tokenIDs,
             "start_sample": start, "end_sample": end]
        }
    }
    let base: any GraniteTranscribing
    var predictions: [GraniteTranscript] = []
    var segments: [STTTranscriptSegment] = []
    init(_ base: any GraniteTranscribing) { self.base = base }
    var maximumAudioSeconds: Double { get async { await base.maximumAudioSeconds } }
    var maximumChunkSeconds: Double { get async { await base.maximumChunkSeconds } }
    func prepare() async throws { try await base.prepare() }
    func unload() {} // Deliberate benchmark-only retention; release() really unloads.
    func release() async { await base.unload() }
    func reset() { predictions.removeAll(); segments.removeAll() }
    func append(_ segment: STTTranscriptSegment) { segments.append(segment) }
    func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
        let result = try await base.transcribe(pcm: pcm)
        predictions.append(result)
        return result
    }
    func result(expectedSamples: Int64) throws -> [Segment] {
        guard predictions.count == segments.count else { throw GraniteError.invalidBundle("segment/output count mismatch") }
        var consumed: Int64 = 0
        var rows: [Segment] = []
        for (segment, prediction) in zip(segments, predictions) {
            guard segment.startSample == consumed, prediction.text == segment.text else {
                throw GraniteError.invalidBundle("noncontiguous or mismatched segment")
            }
            consumed += Int64(segment.sampleCount)
            rows.append(Segment(transcript: prediction, start: segment.startSample, end: consumed))
        }
        guard consumed == expectedSamples else { throw GraniteError.invalidBundle("audio samples were omitted") }
        return rows
    }
}

private enum DeviceBenchmark {
    struct LifecycleEvent: Sendable, Codable {
        let state: String
        let uptime: Double
    }
    static let lifecycle = Mutex<[LifecycleEvent]>([])
    static func recordLifecycle(_ phase: ScenePhase) {
        let name: String
        switch phase {
        case .active: name = "active"
        case .inactive: name = "inactive"
        case .background: name = "background"
        @unknown default: name = "unknown"
        }
        lifecycle.withLock { $0.append(LifecycleEvent(state: name, uptime: ProcessInfo.processInfo.systemUptime)) }
        print("Scene phase:", name)
    }
    static func lifecycleReport(from start: Double, to end: Double) -> [String: Any] {
        let events = lifecycle.withLock { $0 }
        let initialState = events.last(where: { $0.uptime <= start })?.state ?? "unknown"
        let during = events.filter { $0.uptime > start && $0.uptime <= end }
        return ["initial_state": initialState,
                "uninterrupted_foreground": initialState == "active" && during.allSatisfy { $0.state == "active" },
                "events": during.map { ["state": $0.state, "seconds_from_start": $0.uptime - start] as [String: Any] }]
    }
    struct SampleState: Sendable {
        var phase = "starting"
        var peak: UInt64 = 0
        var minimumAvailable = UInt64.max
    }
    static let signposter = OSSignposter(subsystem: "STTCoreAI", category: "DeviceBenchmark")
    static func option(_ key: String) -> String? {
        let args = ProcessInfo.processInfo.arguments
        guard let index = args.firstIndex(of: key), index + 1 < args.count else { return nil }
        return args[index + 1]
    }
    static func write(_ value: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .atomic)
    }
    static func verify(_ directory: URL) throws -> Int {
        struct Entry: Decodable { let path: String; let bytes: Int; let sha256: String }
        let entries = try JSONDecoder().decode([Entry].self, from: Data(contentsOf: directory.appendingPathComponent("SHA256.json")))
        for entry in entries {
            let file = try FileHandle(forReadingFrom: directory.appendingPathComponent(entry.path))
            defer { try? file.close() }
            var hash = SHA256(), count = 0
            while true {
                // FileHandle's bridged NSData may outlive its Swift binding
                // until the worker's autorelease pool drains. Bound verification
                // memory independently of the multi-gigabyte bundle size.
                let size = try autoreleasepool {
                    guard let data = try file.read(upToCount: 1024 * 1024), !data.isEmpty else { return 0 }
                    hash.update(data: data)
                    return data.count
                }
                if size == 0 { break }
                count += size
            }
            let actual = hash.finalize().map { String(format: "%02x", $0) }.joined()
            guard count == entry.bytes, actual == entry.sha256 else { throw GraniteError.invalidBundle("checksum mismatch: \(entry.path)") }
        }
        return entries.count
    }
    static func run(progress: @escaping @Sendable (String) async -> Void) async throws -> String {
        setbuf(stdout, nil)
        guard let modelName = option("--model"), let audioName = option("--audio") else {
            throw GraniteError.invalidBundle("Pass --model and --audio relative to Documents.")
        }
        let root = URL.documentsDirectory
        let output = root.appendingPathComponent(option("--output") ?? "benchmark-result.json")
        let state = Mutex(SampleState())
        let started = ProcessInfo.processInfo.systemUptime
        let sampler = Task.detached {
            var lastHeartbeat = 0.0
            while !Task.isCancelled {
                let memory = footprint(), available = UInt64(os_proc_available_memory())
                let phase = state.withLock { value in
                    value.peak = max(value.peak, memory)
                    value.minimumAvailable = min(value.minimumAvailable, available)
                    return value.phase
                }
                let elapsed = ProcessInfo.processInfo.systemUptime - started
                if elapsed - lastHeartbeat >= 5 {
                    lastHeartbeat = elapsed
                    let message = "\(phase) — \(Int(elapsed)) s elapsed; footprint \(memory / 1_000_000) MB; app headroom \(available / 1_000_000) MB; thermal \(ProcessInfo.processInfo.thermalState.rawValue)"
                    print(message)
                    try? write(["phase": phase, "elapsed_seconds": elapsed, "footprint_bytes": memory,
                                "available_app_bytes": available, "thermal": ProcessInfo.processInfo.thermalState.rawValue],
                               to: output.appendingPathExtension("progress.json"))
                    // Keep UI rendering out of the measured inference/ANE trace.
                    if phase != "Warmup" && !phase.hasPrefix("Run ") { await progress(message) }
                }
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        defer { sampler.cancel() }
        var verifiedFiles = 0
        if ProcessInfo.processInfo.arguments.contains("--verify-bundle") {
            state.withLock { $0.phase = "Verifying model files" }
            verifiedFiles = try verify(root.appendingPathComponent(modelName))
            print("Verified", verifiedFiles, "model files; footprint", footprint(), "app headroom", os_proc_available_memory())
        }
        state.withLock { $0.phase = "Preparing model"; $0.peak = footprint(); $0.minimumAvailable = UInt64(os_proc_available_memory()) }
        let preparationStart = ProcessInfo.processInfo.systemUptime
        let bundle = try GraniteModelBundle(directory: root.appendingPathComponent(modelName))
        let preparationEvents = Mutex<[GranitePreparationProgress]>([])
        let preparationProgress: @Sendable (GranitePreparationProgress) async -> Void = { event in
            let label: String
            if event.phase != .starting { preparationEvents.withLock { $0.append(event) } }
            if event.phase == .ready {
                label = "Prepared \(event.completedAssets)/\(event.totalAssets): \(event.asset).aimodel — \(String(format: "%.2f", event.seconds)) s, \(event.functionCount) functions"
                print(label)
            } else if event.phase == .retrying {
                label = "Retrying \(event.asset).aimodel after \(String(format: "%.2f", event.seconds)) s: \(event.detail ?? "load failure")"
                print(label)
            } else {
                label = "Preparing \(event.asset).aimodel — \(event.completedAssets)/\(event.totalAssets) ready"
            }
            state.withLock { $0.phase = label }
            if event.phase != .starting {
                let memory = memorySnapshot()
                print("Preparation memory", event.asset, memory)
                try? write(["asset": event.asset, "completed_assets": event.completedAssets, "memory": memory],
                           to: output.appendingPathExtension("preparation.json"))
            }
            await progress(label)
        }
        let arguments = ProcessInfo.processInfo.arguments
        let retainAllShapes: Bool? = arguments.contains("--all-shapes") ? true
            : (arguments.contains("--active-shapes") ? false : nil)
        let base = try bundle.makeTranscriber(retainAllShapes: retainAllShapes, preparationProgress: preparationProgress)
        let activeShapes = (base as? GraniteTiledTranscriber)?.retainAllShapes != true
        let runtime = BenchmarkRuntime(base)
        let vad = try option("--vad").map { try SileroVAD(directory: root.appendingPathComponent($0)) }
        let recording = try STTRecordingTranscriber(runtime: runtime, vad: vad)
        try await runtime.prepare()
        try await vad?.prepare()
        let preparation = ProcessInfo.processInfo.systemUptime - preparationStart
        let loadLifecycle = lifecycleReport(from: preparationStart, to: preparationStart + preparation)
        let loadMemory = state.withLock { ["peak_client_footprint_bytes": $0.peak, "minimum_available_app_bytes": $0.minimumAvailable] }
        print("Prepared model in", preparation, "seconds")
        let loadSnapshot = memorySnapshot()
        try write(["load_seconds": preparation, "load_memory": loadMemory, "load_instant_memory": loadSnapshot,
                   "load_lifecycle": loadLifecycle,
                   "preparation_assets": try JSONSerialization.jsonObject(with: JSONEncoder().encode(preparationEvents.withLock { $0 }))],
                  to: output.appendingPathExtension("preparation.json"))
        if let settle = option("--settle").flatMap(Double.init), settle > 0 {
            try await Task.sleep(for: .seconds(settle))
            print("Settled preparation memory", memorySnapshot())
        }
        if ProcessInfo.processInfo.arguments.contains("--prepare-only") {
            try write(["complete": true, "prepare_only": true, "load_seconds": preparation,
                       "before_settle": loadSnapshot, "after_settle": memorySnapshot(), "load_lifecycle": loadLifecycle], to: output)
            await runtime.release()
            return "Preparation complete."
        }
        await progress("Prepared. Running warmup and timed passes…")
        func transcribe(_ name: String, phase: String) async throws -> [String: Any] {
            state.withLock { $0.phase = phase; $0.peak = footprint(); $0.minimumAvailable = UInt64(os_proc_available_memory()) }
            await runtime.reset()
            let url = root.appendingPathComponent(name)
            let file = try AVAudioFile(forReading: url)
            guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1 else {
                throw GraniteError.invalidBundle("benchmark expects mono 16 kHz WAV")
            }
            let begin = Mutex(0.0)
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            let scope = signposter.beginInterval("Granite recording", id: signposter.makeSignpostID(), "\(phase, privacy: .public)")
            try await recording.transcribe(fileURL: url, onPrepared: {
                begin.withLock { $0 = ProcessInfo.processInfo.systemUptime }
            }, onSegment: { segment in await runtime.append(segment) })
            let end = ProcessInfo.processInfo.systemUptime
            let start = begin.withLock { $0 }
            let seconds = end - start
            signposter.endInterval("Granite recording", scope)
            let segments = try await runtime.result(expectedSamples: file.length)
            let memory = state.withLock { ["peak_client_footprint_bytes": $0.peak, "minimum_available_app_bytes": $0.minimumAvailable] }
            return ["seconds": seconds, "segments": segments.map(\.json), "consumed_samples": file.length,
                    "text": segments.map { $0.transcript.text.trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator: " "),
                    "memory": memory, "memory_at_end": memorySnapshot(), "lifecycle": lifecycleReport(from: start, to: end),
                    "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue]
        }
        let warmup = try await transcribe(option("--warmup") ?? audioName, phase: "Warmup")
        print("Warmup", warmup["seconds"]!, warmup["text"]!)
        if let delay = option("--trace-delay").flatMap(Double.init) {
            state.withLock { $0.phase = "Waiting for trace attachment" }
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(delay))
        }
        let source = try AVAudioFile(forReading: root.appendingPathComponent(audioName))
        var runs: [[String: Any]] = []
        var report: [String: Any] = ["model": modelName, "revision": GraniteModelBundle.revision,
            "weight_precision": bundle.weightPrecision, "activation_precision": bundle.activationPrecision,
            "shape_residency": activeShapes ? "selected" : "all",
            "os": ProcessInfo.processInfo.operatingSystemVersionString, "device_architecture": AIModel.deviceArchitectureName,
            "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
            "verified_model_files": verifiedFiles, "audio": audioName, "audio_seconds": Double(source.length) / 16000,
            "load_seconds": preparation, "load_memory": loadMemory, "load_lifecycle": loadLifecycle,
            "load_instant_memory": loadSnapshot,
            "warmup": warmup, "vad": option("--vad") ?? "none",
            "preparation_assets": try JSONSerialization.jsonObject(with: JSONEncoder().encode(preparationEvents.withLock { $0 })),
            "encoder_tile_buckets": bundle.tiles?.encoderBuckets ?? [], "editor_position_buckets": bundle.editorPositionBuckets,
            "complete": false,
            "scope": "Public STTRecordingTranscriber and default ANE-preferring runtime. Timing begins after preparation, includes bounded WAV conversion, chunking, inference and decoding; excludes JSON serialization. Benchmark wrapper retains runtime across runs. Footprint sampled every 50 ms, excluding external driver allocations; app headroom is os_proc_available_memory, not system free RAM. Placement requires a separate trace."]
        for index in 0..<max(1, Int(option("--runs") ?? "3") ?? 3) {
            let result = try await transcribe(audioName, phase: "Run \(index + 1)")
            runs.append(result)
            report["runs"] = runs
            try write(report, to: output)
            print("Run", index + 1, result["seconds"]!, result["text"]!)
        }
        await runtime.release()
        report["complete"] = true
        try write(report, to: output)
        return "Complete. Preparation: \(preparation) s. Runs: \(runs.map { $0["seconds"]! }).\n\n\(runs.last!["text"]!)"
    }
    static func footprint() -> UInt64 {
        vmInfo()?.phys_footprint ?? 0
    }
    static func memorySnapshot() -> [String: UInt64] {
        guard let info = vmInfo() else { return ["task_info_failed": 1] }
        return ["client_footprint_bytes": info.phys_footprint,
                "client_peak_bytes": UInt64(max(0, info.ledger_phys_footprint_peak)),
                "neural_footprint_bytes": UInt64(max(0, info.ledger_tag_neural_footprint)),
                "neural_footprint_compressed_bytes": UInt64(max(0, info.ledger_tag_neural_footprint_compressed)),
                "neural_nofootprint_bytes": UInt64(max(0, info.ledger_tag_neural_nofootprint)),
                "neural_nofootprint_total_bytes": UInt64(max(0, info.ledger_tag_neural_nofootprint_total)),
                "neural_nofootprint_peak_bytes": UInt64(max(0, info.ledger_tag_neural_nofootprint_peak)),
                "available_app_bytes": UInt64(os_proc_available_memory())]
    }
    static func vmInfo() -> task_vm_info_data_t? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? info : nil
    }
}
