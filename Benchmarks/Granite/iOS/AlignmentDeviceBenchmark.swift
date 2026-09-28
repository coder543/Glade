import CoreAI
import Darwin
import Foundation
import STTCoreAI
import Synchronization

extension DeviceBenchmark {
    private struct AlignmentSegment: Decodable {
        let startSample: Int
        let sampleCount: Int
        let text: String
    }

    /// Matches the Mac alignment benchmark's supplied transcript and segmentation.
    /// Raw classes are retained so timestamp repair cannot hide numerical changes.
    static func runAlignment(modelDirectory: URL, metadata: [String: Any], output: URL,
                             state: borrowing Mutex<SampleState>, verifiedFiles: Int,
                             onPreparationStage: @escaping @Sendable (String) -> Void,
                             progress: @escaping @Sendable (String) async -> Void) async throws -> String {
        guard !ProcessInfo.processInfo.arguments.contains("--two-pass"), option("--vad") == nil,
              (option("--text") != nil) != (option("--segments") != nil) else {
            throw GraniteError.invalidBundle("alignment needs --text FILE or --segments JSON, without --two-pass or --vad")
        }
        let stages = Mutex<[String: [Double]]>([:])
        let events = Mutex<[GranitePreparationProgress]>([])
        let bundle = try QwenForcedAlignerBundle(directory: modelDirectory)
        let initialization = ProcessInfo.processInfo.systemUptime
        let runtime = try QwenForcedAligner(bundle: bundle, preparationProgress: { event in
            if event.phase != .starting { events.withLock { $0.append(event) } }
            let label: String
            switch event.phase {
            case .starting: label = "Preparing \(event.asset)"
            case .ready: label = "Prepared \(event.asset) in \(String(format: "%.2f", event.seconds)) seconds"
            case .retrying: label = "Retrying \(event.asset): \(event.detail ?? "load failure")"
            }
            print(label)
            onPreparationStage(label)
            await progress(label)
        }, stageTiming: { name, seconds in stages.withLock { $0[name, default: []].append(seconds) } })
        let initializationSeconds = ProcessInfo.processInfo.systemUptime - initialization
        let begin = ProcessInfo.processInfo.systemUptime
        let thermalBefore = ProcessInfo.processInfo.thermalState.rawValue
        try await runtime.prepare()
        let preparation = ProcessInfo.processInfo.systemUptime - begin
        let preparationStages = stages.withLock { $0 }
        let loadMemory = state.withLock { ["peak_client_footprint_bytes": $0.peak, "minimum_available_app_bytes": $0.minimumAvailable] }
        let loadLifecycle = lifecycleReport(from: begin, to: begin + preparation)
        let preparationEvents = try JSONSerialization.jsonObject(with: JSONEncoder().encode(events.withLock { $0 }))
        let preparationReport: [String: Any] = ["load_seconds": preparation, "load_memory": loadMemory,
            "load_lifecycle": loadLifecycle, "preparation_stages": preparationStages,
            "preparation_assets": preparationEvents, "thermal_start": thermalBefore,
            "thermal_end": ProcessInfo.processInfo.thermalState.rawValue]
        try write(preparationReport, to: output.appendingPathExtension("preparation.json"))
        print("Prepared model in", preparation, "seconds")
        if ProcessInfo.processInfo.arguments.contains("--prepare-only") {
            var report = preparationReport
            report["complete"] = true; report["prepare_only"] = true
            try write(report, to: output)
            try await runtime.unload()
            return "Preparation complete."
        }
        if let settle = option("--settle").flatMap(Double.init), settle > 0 {
            state.withLock { $0.phase = "Settling after preparation" }
            try await Task.sleep(for: .seconds(settle))
        }
        let root = URL.documentsDirectory
        let audio = option("--audio")!
        let reader = try STTAudioFileReader(url: root.appendingPathComponent(audio))
        var pcm: [Float] = []
        while let part = try reader.read() { pcm += part }
        let segments: [AlignmentSegment]
        if let path = option("--segments") {
            segments = try JSONDecoder().decode([AlignmentSegment].self, from: Data(contentsOf: root.appendingPathComponent(path)))
        } else {
            segments = [AlignmentSegment(startSample: 0, sampleCount: pcm.count,
                text: try String(contentsOf: root.appendingPathComponent(option("--text")!), encoding: .utf8))]
        }
        var end = 0
        for segment in segments {
            guard segment.startSample == end, segment.sampleCount > 0,
                  segment.sampleCount <= pcm.count - end, !segment.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw GraniteError.invalidBundle("alignment plan must contain ordered, contiguous, nonempty segments")
            }
            end += segment.sampleCount
        }
        guard end == pcm.count else { throw GraniteError.invalidBundle("alignment plan must cover every sample") }
        await progress("Prepared. Aligning supplied transcript…")
        var expected: [Int]?
        func align(phase: String) async throws -> [String: Any] {
            state.withLock { $0.phase = phase; $0.peak = footprint(); $0.minimumAvailable = UInt64(os_proc_available_memory()) }
            stages.withLock { $0.removeAll() }
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            let start = ProcessInfo.processInfo.systemUptime
            let interval = signposter.beginInterval("Qwen recording", id: signposter.makeSignpostID())
            var results: [QwenAlignmentResult] = []
            for segment in segments {
                let samples = segments.count == 1 ? pcm : Array(pcm[segment.startSample..<(segment.startSample + segment.sampleCount)])
                results.append(try await runtime.align(pcm: samples, transcript: segment.text, language: option("--language") ?? "en"))
            }
            signposter.endInterval("Qwen recording", interval)
            let finish = ProcessInfo.processInfo.systemUptime
            let classes = results.flatMap(\.timestampClasses)
            guard expected == nil || expected == classes else { throw GraniteError.invalidBundle("unstable alignment timestamp classes") }
            expected = classes
            let objects = try results.map { try JSONSerialization.jsonObject(with: JSONEncoder().encode($0)) }
            return ["seconds": finish - start, "rtfx": Double(pcm.count) / 16000 / (finish - start),
                "consumed_samples": pcm.count, "thermal_start": thermal,
                "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "lifecycle": lifecycleReport(from: start, to: finish), "stage_timings": stages.withLock { $0 },
                "memory": state.withLock { ["peak_client_footprint_bytes": $0.peak, "minimum_available_app_bytes": $0.minimumAvailable] },
                "segments": zip(segments, objects).map {
                    ["start_sample": $0.startSample, "sample_count": $0.sampleCount, "result": $1] as [String: Any]
                }]
        }
        // Same complete-plan warmup as the Mac benchmark, independent of ASR's --warmup option.
        let warmup = try await align(phase: "Warmup")
        try await waitForTrace(state: state)
        var report: [String: Any] = ["model": modelDirectory.lastPathComponent, "bundle_metadata": metadata,
            "host_build_configuration": hostBuildConfiguration, "backend": "Core AI, ANE preferred",
            "os": ProcessInfo.processInfo.operatingSystemVersionString, "device_architecture": AIModel.deviceArchitectureName,
            "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled, "verified_model_files": verifiedFiles,
            "initialization_seconds": initializationSeconds, "load_seconds": preparation,
            "load_memory": loadMemory, "load_lifecycle": loadLifecycle, "preparation_assets": preparationEvents,
            "preparation_stages": preparationStages, "warmup": warmup, "audio": audio,
            "audio_seconds": Double(pcm.count) / 16000, "complete": false,
            "scope": "Same supplied transcript and contiguous segment plan as Mac. Includes frontend, tokenization, neural graphs and timestamp repair; excludes initialization, preparation, file I/O, warmup and JSON. Placement measured separately."]
        var runs: [[String: Any]] = []
        for index in 0..<max(1, Int(option("--runs") ?? "3") ?? 3) {
            let row = try await align(phase: "Run \(index + 1)")
            runs.append(row); report["runs"] = runs
            try write(report, to: output)
            print("Run", index + 1, row["seconds"]!, "seconds")
        }
        try await runtime.unload()
        report["complete"] = true
        try write(report, to: output)
        return "Complete. Preparation: \(String(format: "%.1f", preparation)) s. Alignment: \(runs.map { $0["seconds"]! })"
    }
}
