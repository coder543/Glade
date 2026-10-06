import AVFoundation
import CoreAI
import CryptoKit
import Darwin
import Foundation
import STTCoreAI
import Synchronization

extension DeviceBenchmark {
    /// Fixed-cadence models keep state throughout each recording. Audio is read
    /// in bounded blocks; only preparation is excluded from processing time.
    static func runStateful(modelDirectory: URL, metadata: [String: Any], output: URL,
                            state: borrowing Mutex<SampleState>, verifiedFiles: Int,
                            onPreparationStage: @escaping @Sendable (String) -> Void,
                            progress: @escaping @Sendable (String) async -> Void) async throws -> String {
        guard !ProcessInfo.processInfo.arguments.contains("--two-pass"), option("--vad") == nil else {
            throw GraniteError.invalidBundle("stateful models use their published streaming policy")
        }
        guard option("--coreml-concurrency") == nil, option("--coreml-hybrid") == nil else {
            throw GraniteError.invalidBundle("stateful models preserve their serial streaming cadence")
        }
        let isCoreMLDiarization = metadata["format"] as? String == "nemotron3-diarization-coreml-v1"
        let isCoreMLASR = metadata["format"] as? String == "nemotron-rnnt-streaming-coreml-v1"
        let isCoreML = isCoreMLDiarization || isCoreMLASR
        let cpuOnly = ProcessInfo.processInfo.arguments.contains("--cpu-only")
        guard !cpuOnly || isCoreML else {
            throw GraniteError.invalidBundle("--cpu-only requires an experimental Core ML stateful bundle")
        }
        let stages = Mutex<[String: [Double]]>([:])
        let preparationEvents = Mutex<[GranitePreparationProgress]>([])
        let preparationProgress: @Sendable (GranitePreparationProgress) async -> Void = { event in
            if event.phase != .starting { preparationEvents.withLock { $0.append(event) } }
            let label = event.phase == .starting
                ? "Preparing \(event.asset).mlmodelc — \(event.completedAssets)/\(event.totalAssets) ready"
                : "Prepared \(event.completedAssets)/\(event.totalAssets): \(event.asset).mlmodelc — \(String(format: "%.2f", event.seconds)) s"
            print(label)
            onPreparationStage(label)
            await progress(label)
        }
        let callback: @Sendable (String, Double) -> Void = { name, seconds in
            stages.withLock { $0[name, default: []].append(seconds) }
            if name.contains("prepare_") {
                print("Prepared", name, "in", seconds, "seconds")
                onPreparationStage("Completed \(name) in \(String(format: "%.2f", seconds)) s")
            }
        }
        let start = ProcessInfo.processInfo.systemUptime
        let isDiarization = metadata["format"] as? String == "nemotron3-diarization-coreai-v1" || isCoreMLDiarization
        let diarizer: NemotronDiarizer?
        let coreMLDiarizer: CoreMLDiarizationBenchmark?
        let asr: NemotronStreamingTranscriber?
        let coreMLASR: CoreMLNemotronStreamingBenchmark?
        let dual: NemotronDualPreviewTranscriber?
        let useDual = ProcessInfo.processInfo.arguments.contains("--dual-preview")
        guard !isDiarization || !useDual else {
            throw GraniteError.invalidBundle("--dual-preview requires Nemotron streaming ASR")
        }
        guard !isCoreMLASR || !useDual else {
            throw GraniteError.invalidBundle("Core ML English ASR currently uses the 1.12-second quality tier")
        }
        let backend = isCoreMLDiarization ? "Experimental Core ML \(cpuOnly ? "CPU-only" : "CPU+ANE") diarization; serial persistent streaming state"
            : (isCoreMLASR ? "Experimental Core ML \(cpuOnly ? "CPU-only" : "CPU+ANE") streaming ASR encoder; CPU RNN-T decoder; serial persistent state" : "Core AI, ANE preferred")
        if isCoreMLDiarization {
            coreMLDiarizer = try CoreMLDiarizationBenchmark(directory: modelDirectory, cpuOnly: cpuOnly,
                stageTiming: callback, preparationProgress: preparationProgress)
            diarizer = nil; asr = nil; coreMLASR = nil; dual = nil
        } else if isDiarization {
            diarizer = try NemotronDiarizer(bundle: NemotronDiarizationModelBundle(directory: modelDirectory), stageTiming: callback)
            coreMLDiarizer = nil; asr = nil; coreMLASR = nil; dual = nil
        } else if isCoreMLASR {
            coreMLASR = try CoreMLNemotronStreamingBenchmark(directory: modelDirectory, cpuOnly: cpuOnly,
                stageTiming: callback, preparationProgress: preparationProgress)
            coreMLDiarizer = nil; diarizer = nil; asr = nil; dual = nil
        } else if useDual {
            dual = try NemotronDualPreviewTranscriber(bundle: NemotronModelBundle(directory: modelDirectory),
                                                      language: "en", stageTiming: callback)
            asr = nil; coreMLASR = nil; diarizer = nil; coreMLDiarizer = nil
        } else {
            asr = try NemotronStreamingTranscriber(bundle: NemotronModelBundle(directory: modelDirectory),
                                                   language: "en", stageTiming: callback)
            diarizer = nil; coreMLDiarizer = nil; coreMLASR = nil; dual = nil
        }
        if let coreMLDiarizer { try await coreMLDiarizer.prepare() }
        if let coreMLASR { try await coreMLASR.prepare() }
        if let diarizer { try await diarizer.prepare() }
        if let asr { try await asr.prepare() }
        if let dual { try await dual.prepare() }
        let preparation = ProcessInfo.processInfo.systemUptime-start
        print("Prepared model in", preparation, "seconds")
        let loadMemory = state.withLock { ["peak_client_footprint_bytes": $0.peak,
            "peak_neural_nofootprint_total_bytes": $0.peakNeural, "peak_combined_attributed_bytes": $0.peakCombined,
            "minimum_available_app_bytes": $0.minimumAvailable] }
        let preparationAssets = try JSONSerialization.jsonObject(with: JSONEncoder().encode(preparationEvents.withLock { $0 }))
        let loadSnapshot = memorySnapshot()
        let preparationStages = stages.withLock { $0 }
        let loadLifecycle = lifecycleReport(from: start, to: start+preparation)
        try write(["load_seconds": preparation, "load_memory": loadMemory, "load_lifecycle": loadLifecycle,
                   "backend": backend,
                   "load_instant_memory": loadSnapshot, "preparation_assets": preparationAssets,
                   "preparation_stages": preparationStages], to: output.appendingPathExtension("preparation.json"))
        var reloadSeconds: [Double] = []
        if ProcessInfo.processInfo.arguments.contains("--prepare-reload") {
            guard coreMLDiarizer != nil || coreMLASR != nil else {
                throw GraniteError.invalidBundle("--prepare-reload requires a Core ML streaming bundle")
            }
            if let coreMLDiarizer { try await coreMLDiarizer.unload() }
            if let coreMLASR { try await coreMLASR.unload() }
            let reloadStart = ProcessInfo.processInfo.systemUptime
            if let coreMLDiarizer { try await coreMLDiarizer.prepare() }
            if let coreMLASR { try await coreMLASR.prepare() }
            reloadSeconds.append(ProcessInfo.processInfo.systemUptime-reloadStart)
            print("Prepared model again after unloading in", reloadSeconds[0], "seconds")
        }
        if ProcessInfo.processInfo.arguments.contains("--prepare-only") {
            try write(["complete": true, "prepare_only": true, "load_seconds": preparation, "preparation_reload_seconds": reloadSeconds,
                       "backend": backend, "bundle_metadata": metadata,
                       "load_memory": loadMemory, "load_lifecycle": loadLifecycle,
                       "load_instant_memory": loadSnapshot, "preparation_assets": preparationAssets], to: output)
            if let coreMLDiarizer { try await coreMLDiarizer.unload() }
            if let coreMLASR { try await coreMLASR.unload() }
            return "Preparation complete."
        }
        await progress("Prepared. Running warmup and timed passes…")
        var expectedTokens: [Int]?, expectedProbabilityHash: String?
        func transcribe(_ name: String, phase: String) async throws -> [String: Any] {
            if let diarizer { try await diarizer.reset() }
            if let coreMLDiarizer { try await coreMLDiarizer.reset() }
            if let asr { try await asr.reset() }
            if let coreMLASR { try await coreMLASR.reset() }
            if let dual { try await dual.reset() }
            let qualityHistory = Mutex<(count: Int, hashes: [String])>((0, []))
            let recordQuality: @Sendable (NemotronStreamingUpdate) -> Void = { update in
                qualityHistory.withLock { history in
                    guard update.encoderUpdates > history.count else { return }
                    history.count = update.encoderUpdates
                    var hash = SHA256()
                    update.tokenIDs.withUnsafeBytes { hash.update(data: $0) }
                    update.tokenFrames.withUnsafeBytes { hash.update(data: $0) }
                    history.hashes.append(hash.finalize().map { String(format: "%02x", $0) }.joined())
                }
            }
            stages.withLock { $0.removeAll() }
            let initialMemory = memorySnapshot()
            state.withLock {
                $0.phase = phase; $0.peak = initialMemory["client_footprint_bytes", default: 0]
                $0.peakNeural = initialMemory["neural_nofootprint_total_bytes", default: 0]
                $0.peakCombined = $0.peak + $0.peakNeural
                $0.minimumAvailable = UInt64(os_proc_available_memory())
            }
            let thermal = ProcessInfo.processInfo.thermalState.rawValue
            let begin = ProcessInfo.processInfo.systemUptime
            let interval = signposter.beginInterval("Stateful recording", id: signposter.makeSignpostID())
            let reader = try STTAudioFileReader(url: URL.documentsDirectory.appendingPathComponent(name))
            var samples = 0, probabilities: [Float] = []
            func consume(_ updates: [NemotronDiarizationUpdate]) throws {
                for update in updates {
                    guard update.startFrame == probabilities.count/8 else { throw GraniteError.invalidBundle("noncontiguous diarization") }
                    probabilities.append(contentsOf: update.probabilities)
                }
            }
            while let pcm = try reader.read(seconds: 0.16) {
                if let diarizer { try consume(try await diarizer.process(pcm: pcm)) }
                if let coreMLDiarizer { try consume(try await coreMLDiarizer.process(pcm: pcm)) }
                if let asr { recordQuality(try await asr.process(pcm: pcm)) }
                if let coreMLASR { recordQuality(try await coreMLASR.process(pcm: pcm)) }
                if let dual {
                    _ = try await dual.process(pcm: pcm, onUpdate: { recordQuality($0.quality) })
                }
                samples += pcm.count
            }
            var final: NemotronStreamingUpdate?
            if let diarizer { try consume(try await diarizer.finish()) }
            if let coreMLDiarizer { try consume(try await coreMLDiarizer.finish()) }
            if let asr { final = try await asr.finish() }
            if let coreMLASR { final = try await coreMLASR.finish() }
            var previewUpdates = 0
            if let dual {
                let result = try await dual.finish()
                final = result.quality; previewUpdates = result.previewEncoderUpdates
            }
            let end = ProcessInfo.processInfo.systemUptime
            signposter.endInterval("Stateful recording", interval)
            var result: [String: Any] = ["seconds": end-begin, "consumed_samples": samples,
                "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "lifecycle": lifecycleReport(from: begin, to: end), "memory_at_end": memorySnapshot(),
                "memory": state.withLock { ["peak_client_footprint_bytes": $0.peak,
                    "peak_neural_nofootprint_total_bytes": $0.peakNeural, "peak_combined_attributed_bytes": $0.peakCombined,
                    "minimum_available_app_bytes": $0.minimumAvailable] },
                "stage_timings": stages.withLock { $0 }]
            if let final {
                guard final.samplesReceived == samples else { throw GraniteError.invalidBundle("streaming samples omitted") }
                if phase != "Warmup" {
                    guard expectedTokens == nil || expectedTokens == final.tokenIDs else { throw GraniteError.invalidBundle("unstable streaming tokens") }
                    expectedTokens = final.tokenIDs
                }
                result["quality_partial_hashes"] = qualityHistory.withLock { $0.hashes }
                result["preview_encoder_updates"] = previewUpdates
                result["text"] = final.text; result["token_ids"] = final.tokenIDs
                result["token_frames"] = final.tokenFrames; result["encoder_updates"] = final.encoderUpdates
            } else {
                let newFrames = metadata["chunk_frames"] as! Int, right = metadata["right_context_frames"] as! Int
                let firstSamples = ((newFrames+right)*8-1)*160+200
                let frames = samples < firstSamples ? samples/160 : max(0, (samples-256)/160+1)
                guard probabilities.count == frames*8, probabilities.allSatisfy(\.isFinite) else {
                    throw GraniteError.invalidBundle("incomplete or nonfinite speaker probabilities")
                }
                let hash = probabilities.withUnsafeBytes { SHA256.hash(data: Data($0)).map { String(format: "%02x", $0) }.joined() }
                if phase != "Warmup" {
                    guard expectedProbabilityHash == nil || expectedProbabilityHash == hash else { throw GraniteError.invalidBundle("unstable diarization") }
                    expectedProbabilityHash = hash
                    try probabilities.withUnsafeBytes { try Data($0).write(to: output.appendingPathExtension("probabilities.f32")) }
                }
                var active = [Int](repeating: 0, count: 8)
                for (index, value) in probabilities.enumerated() where value > 0.5 { active[index%8] += 1 }
                result["probability_sha256"] = hash; result["speaker_active_frames"] = active
                result["frames"] = frames; result["text"] = "\(frames) speaker frames"
            }
            return result
        }
        let audio = option("--audio")!
        let warmup = try await transcribe(option("--warmup") ?? audio, phase: "Warmup")
        try await waitForTrace(state: state)
        var report: [String: Any] = ["model": modelDirectory.lastPathComponent, "bundle_metadata": metadata,
            "dual_preview": useDual, "host_build_configuration": hostBuildConfiguration,
            "backend": backend,
            "os": ProcessInfo.processInfo.operatingSystemVersionString, "device_architecture": AIModel.deviceArchitectureName,
            "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled, "verified_model_files": verifiedFiles,
            "load_seconds": preparation, "load_memory": loadMemory, "load_lifecycle": loadLifecycle,
            "load_instant_memory": loadSnapshot, "preparation_assets": preparationAssets,
            "preparation_stages": preparationStages, "warmup": warmup, "audio": audio,
            "complete": false,
            "scope": "Bounded file reading/conversion, frontend, persistent streaming model, cache updates and output delivery. Excludes preparation, warmup, JSON and probability-file writing. No real-time waits; hardware placement requires a separate trace."]
        if isCoreML {
            report["coreml_requested_compute_units"] = cpuOnly ? "cpuOnly" : "cpuAndNeuralEngine"
            report["coreml_prediction_api"] = "async"
            report["preparation_reload_seconds"] = reloadSeconds
            report["coreml_specialization_strategy"] = option("--coreml-strategy") ?? "fastPrediction"
            report["coreml_fresh_source_path"] = ProcessInfo.processInfo.arguments.contains("--fresh-coreml-source")
            report["coreml_encoder_concurrency"] = 1
            report["coreml_load_scope"] = "Loading precompiled .mlmodelc packages; any on-device specialization is included and not independently observed. Source compilation is measured separately."
            if let policyData = try? Data(contentsOf: modelDirectory.appendingPathComponent("runtime.json")),
               let policy = try? JSONSerialization.jsonObject(with: policyData) {
                report["coreml_runtime_policy"] = policy
            }
        }
        var runs: [[String: Any]] = []
        for index in 0..<max(1, Int(option("--runs") ?? "3") ?? 3) {
            let row = try await transcribe(audio, phase: "Run \(index+1)")
            runs.append(row); report["runs"] = runs
            report["audio_seconds"] = Double(row["consumed_samples"] as! Int)/16000
            try write(report, to: output)
            print("Run", index+1, row["seconds"]!, row["text"]!)
        }
        if let asr { try await asr.unload() }
        if let dual { try await dual.unload() }
        if let coreMLDiarizer { try await coreMLDiarizer.unload() }
        if let coreMLASR { try await coreMLASR.unload() }
        report["complete"] = true
        try write(report, to: output)
        return "Complete. Preparation: \(preparation) s. Runs: \(runs.map { $0["seconds"]! })"
    }
}
