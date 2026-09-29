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
        let stages = Mutex<[String: [Double]]>([:])
        let callback: @Sendable (String, Double) -> Void = { name, seconds in
            stages.withLock { $0[name, default: []].append(seconds) }
            if name.contains("prepare_") {
                print("Prepared", name, "in", seconds, "seconds")
                onPreparationStage("Completed \(name) in \(String(format: "%.2f", seconds)) s")
            }
        }
        let isDiarization = metadata["format"] as? String == "nemotron3-diarization-coreai-v1"
        let diarizer: NemotronDiarizer?
        let asr: NemotronStreamingTranscriber?
        let dual: NemotronDualPreviewTranscriber?
        let useDual = ProcessInfo.processInfo.arguments.contains("--dual-preview")
        if isDiarization {
            diarizer = try NemotronDiarizer(bundle: NemotronDiarizationModelBundle(directory: modelDirectory), stageTiming: callback)
            asr = nil; dual = nil
        } else if useDual {
            dual = try NemotronDualPreviewTranscriber(bundle: NemotronModelBundle(directory: modelDirectory),
                                                      language: "en", stageTiming: callback)
            asr = nil; diarizer = nil
        } else {
            asr = try NemotronStreamingTranscriber(bundle: NemotronModelBundle(directory: modelDirectory),
                                                   language: "en", stageTiming: callback)
            diarizer = nil; dual = nil
        }
        let start = ProcessInfo.processInfo.systemUptime
        if let diarizer { try await diarizer.prepare() }
        if let asr { try await asr.prepare() }
        if let dual { try await dual.prepare() }
        let preparation = ProcessInfo.processInfo.systemUptime-start
        print("Prepared model in", preparation, "seconds")
        let loadMemory = state.withLock { ["peak_client_footprint_bytes": $0.peak, "minimum_available_app_bytes": $0.minimumAvailable] }
        let preparationStages = stages.withLock { $0 }
        let loadLifecycle = lifecycleReport(from: start, to: start+preparation)
        try write(["load_seconds": preparation, "load_memory": loadMemory, "load_lifecycle": loadLifecycle,
                   "preparation_stages": preparationStages], to: output.appendingPathExtension("preparation.json"))
        if ProcessInfo.processInfo.arguments.contains("--prepare-only") {
            try write(["complete": true, "prepare_only": true, "load_seconds": preparation,
                       "load_memory": loadMemory, "load_lifecycle": loadLifecycle], to: output)
            return "Preparation complete."
        }
        await progress("Prepared. Running warmup and timed passes…")
        var expectedTokens: [Int]?, expectedProbabilityHash: String?
        func transcribe(_ name: String, phase: String) async throws -> [String: Any] {
            if let diarizer { try await diarizer.reset() }
            if let asr { try await asr.reset() }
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
            state.withLock { $0.phase = phase; $0.peak = footprint(); $0.minimumAvailable = UInt64(os_proc_available_memory()) }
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
                if let asr { recordQuality(try await asr.process(pcm: pcm)) }
                if let dual {
                    _ = try await dual.process(pcm: pcm, onUpdate: { recordQuality($0.quality) })
                }
                samples += pcm.count
            }
            var final: NemotronStreamingUpdate?
            if let diarizer { try consume(try await diarizer.finish()) }
            if let asr { final = try await asr.finish() }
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
                "memory": state.withLock { ["peak_client_footprint_bytes": $0.peak, "minimum_available_app_bytes": $0.minimumAvailable] },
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
            "dual_preview": useDual, "host_build_configuration": hostBuildConfiguration, "backend": "Core AI, ANE preferred",
            "os": ProcessInfo.processInfo.operatingSystemVersionString, "device_architecture": AIModel.deviceArchitectureName,
            "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory,
            "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled, "verified_model_files": verifiedFiles,
            "load_seconds": preparation, "load_memory": loadMemory, "load_lifecycle": loadLifecycle,
            "preparation_stages": preparationStages, "warmup": warmup, "audio": audio,
            "complete": false,
            "scope": "Bounded file reading/conversion, frontend, persistent streaming model, cache updates and output delivery. Excludes preparation, warmup, JSON and probability-file writing. No real-time waits; hardware placement requires a separate trace."]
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
        report["complete"] = true
        try write(report, to: output)
        return "Complete. Preparation: \(preparation) s. Runs: \(runs.map { $0["seconds"]! })"
    }
}
