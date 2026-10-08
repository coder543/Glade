import AVFoundation
import Darwin
import FluidAudio
import Foundation
import Synchronization

@main struct Benchmark {
    static func main() async {
        do {
            let args = CommandLine.arguments
            if args.contains("--paradee-stages") {try await ParadeeStages.run(args:args);return}
            if args.contains("--paradee") {try await ParadeeControl.run(args:args);return}
            func option(_ key: String) -> String? {
                guard let i = args.firstIndex(of: key), i + 1 < args.count else { return nil }
                return args[i + 1]
            }
            guard let directory = option("--models"), let reference = option("--reference"), let output = option("--output") else {
                throw NSError(domain: "Use --models ROOT --reference JSON --output JSON [--version v3|legacy]", code: 1)
            }
            let fixture = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(filePath: reference))) as? [String: Any]
            guard let phonemes = fixture?["phonemes"] as? String else { throw NSError(domain: "Missing phonemes", code: 1) }
            let versionName = option("--version") ?? "v3"
            guard let version = KokoroAneVersion(rawValue: versionName) else { throw NSError(domain: "Unknown version", code: 1) }
            let store = KokoroAneModelStore(directory: URL(filePath: directory), version: version)
            let manager = KokoroAneManager(defaultVoice: "af_heart", modelStore: store, version: version)
            let peaks = Mutex<[String: UInt64]>([:])
            let sampler = Task.detached {
                while !Task.isCancelled {
                    let sample = memory()
                    peaks.withLock { p in for (key, value) in sample { p[key] = max(p[key, default: 0], value) } }
                    try? await Task.sleep(for: .milliseconds(20))
                }
            }
            defer { sampler.cancel() }
            let begin = ProcessInfo.processInfo.systemUptime
            print("Preparing FluidAudio Kokoro \(versionName)")
            try await store.loadIfNeeded()
            _ = try await store.voicePack("af_heart")
            let prepare = ProcessInfo.processInfo.systemUptime - begin
            print("Prepared in \(prepare) seconds")
            if let plan = option("--chunks") {
                try await FluidLongForm.run(manager: manager, planURL: URL(filePath: plan),
                    chunkSet: option("--chunk-set") ?? "chunks", output: URL(filePath: output),
                    version: versionName, preparation: prepare, memory: { peaks.withLock { $0 } })
                await manager.cleanup()
                return
            }
            var result = try await manager.synthesizeFromPhonemesDetailed(phonemes, voice: "af_heart", speed: 1)
            var seconds: [Double] = [], stageRuns: [[String: Double]] = []
            let runs = max(1, Int(option("--runs") ?? "5") ?? 5)
            for _ in 0..<runs {
                let start = ProcessInfo.processInfo.systemUptime
                result = try await manager.synthesizeFromPhonemesDetailed(phonemes, voice: "af_heart", speed: 1)
                seconds.append(ProcessInfo.processInfo.systemUptime - start)
                let t = result.timings
                stageRuns.append(["albert":t.albert,"postAlbert":t.postAlbert,"alignment":t.alignment,"prosody":t.prosody,
                    "noise":t.noise,"vocoder":t.vocoder,"tail":t.tail,"nativeSource":t.nativeSource,"decoder":t.decoder,"generator":t.generator])
            }
            guard result.samples.allSatisfy({ $0.isFinite }), !result.samples.isEmpty else {
                throw NSError(domain: "Invalid generated samples", code: 1)
            }
            let median = seconds.sorted()[seconds.count/2]
            let report: [String: Any] = ["runtime":"FluidAudio","source_revision":"0c0f113e8db4b862b19a99ce9fd7c9da73324f5f",
                "version":versionName,"preparation_seconds":prepare,"seconds":seconds,"median_seconds":median,
                "audio_seconds":result.durationSeconds,"rtfx":result.durationSeconds/median,"used_fast_vocoder":result.usedFastVocoder,
                "encoder_tokens":result.encoderTokens,"acoustic_frames":result.acousticFrames,"input_ids":result.inputIds,
                "token_durations":result.predictedDurations,"phonemes":phonemes,"stages_ms":stageRuns,
                "sampled_peak_memory":peaks.withLock { $0 },"memory":memory()]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: URL(filePath: output))
            let format = AVAudioFormat(standardFormatWithSampleRate: Double(result.sampleRate), channels: 1)!
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(result.samples.count))!
            buffer.frameLength = buffer.frameCapacity
            result.samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count) }
            let file = try AVAudioFile(forWriting: URL(filePath: output + ".wav"), settings: format.settings)
            try file.write(from: buffer)
            print("\(result.durationSeconds)s audio in \(median)s: \(result.durationSeconds/median)x")
            await manager.cleanup()
        } catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8));exit(1)
        }
    }
    static func memory() -> [String: UInt64] {
        var info = task_vm_info_data_t(), count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        guard status == KERN_SUCCESS else { return [:] }
        let neural = UInt64(max(0,info.ledger_tag_neural_nofootprint_total))
        return ["phys_footprint_bytes":info.phys_footprint,"neural_nofootprint_bytes":neural,
            "phys_footprint_plus_neural_bytes":info.phys_footprint+neural,"resident_bytes":info.resident_size]
    }
}
