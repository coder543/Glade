import AVFoundation
import Darwin
import Foundation
import Glade
import Synchronization

@main struct PocketBenchmark {
    static func main() async {
        do {
            let args = CommandLine.arguments
            func option(_ key: String) -> String? { guard let i = args.firstIndex(of: key), i+1 < args.count else { return nil }; return args[i+1] }
            guard let path = option("--model"), let output = option("--output") else {
                throw PocketError.invalidBundle("pocket-coreai-bench --model DIR --output JSON [--text TEXT | --text-file FILE] [--device automatic|gpu|cpu]")
            }
            let text = try option("--text-file").map { try String(contentsOf: URL(filePath: $0), encoding: .utf8) } ?? option("--text") ??
                "Hello, this is a test of speech synthesis on the Apple Neural Engine."
            guard let policy = KokoroSynthesizer.ComputePolicy(rawValue: option("--device") ?? "automatic") else { throw PocketError.invalidBundle("unknown compute policy") }
            let timings = Mutex<[String: [Double]]>([:]), peaks = Mutex<[String: UInt64]>([:])
            let sampler = Task.detached {
                while !Task.isCancelled {
                    peaks.withLock { p in for (k,v) in memory() { p[k] = max(p[k,default:0],v) } }
                    try? await Task.sleep(for: .milliseconds(20))
                }
            }
            defer { sampler.cancel() }
            let bundle = try PocketModelBundle(directory: URL(filePath: path))
            if args.contains("--clear-cache") { try STTModelCache.deleteEntries(in: bundle.directory) }
            let begin = ProcessInfo.processInfo.systemUptime
            let runtime = try PocketSynthesizer(bundle: bundle, computePolicy: policy,
                codecBatchSize: Int(option("--codec-batch") ?? "8") ?? 8, language:option("--language"),voice:option("--voice"),
                stageTiming: { name, time in timings.withLock { $0[name,default:[]].append(time) } })
            try await runtime.prepare(); let preparation = ProcessInfo.processInfo.systemUptime - begin
            let preparationMemory = peaks.withLock { $0 }
            print("Prepared Pocket in \(preparation)s")
            _ = try await runtime.synthesize(text: "Hello world.")
            if let ready = option("--ready-file") { try Data().write(to: URL(filePath: ready)) }
            if let release = option("--release-file") {
                while !FileManager.default.fileExists(atPath: release) { try await Task.sleep(for: .milliseconds(50)) }
            }
            timings.withLock { $0.removeAll() }
            peaks.withLock { $0.removeAll() }
            var seconds = [Double](), result: PocketSynthesis?
            for _ in 0..<max(1, Int(option("--runs") ?? "1") ?? 1) {
                result = nil
                let start = ProcessInfo.processInfo.systemUptime
                result = try await runtime.synthesize(text:text,language:option("--language"),voice:option("--voice"))
                seconds.append(ProcessInfo.processInfo.systemUptime - start)
            }
            guard let result else { throw PocketError.invalidBundle("missing synthesis result") }
            peaks.withLock { p in for (k,v) in memory() { p[k] = max(p[k,default:0],v) } }
            let inferenceMemory = peaks.withLock { $0 }
            sampler.cancel()
            let median = seconds.sorted()[seconds.count/2]
            let waveform = output + ".wav", format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
            let file = try AVAudioFile(forWriting: URL(filePath: waveform), settings: format.settings)
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(result.pcm.count))!
            buffer.frameLength = buffer.frameCapacity
            result.pcm.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count) }
            try file.write(from: buffer)
            let report: [String: Any] = ["runtime": "Pocket Core AI", "device_preference": policy.rawValue,
                "text": text, "preparation_seconds": preparation, "seconds": seconds, "median_seconds": median,
                "audio_seconds": result.audioSeconds, "rtfx": result.audioSeconds/median, "latent_frames": result.latentFrames,
                "stages_seconds": timings.withLock { $0.mapValues { $0.reduce(0,+) } },
                "stage_calls": timings.withLock { $0.mapValues(\.count) },
                "sampled_peak_memory": inferenceMemory, "preparation_peak_memory": preparationMemory,
                "memory_scope": "Timed synthesis only; preparation measured separately; excludes WAV writing", "waveform": waveform]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: URL(filePath: output))
            print("\(result.audioSeconds)s audio in \(median)s: \(result.audioSeconds/median)x")
            try await runtime.unload()
        } catch { FileHandle.standardError.write(Data("\(error)\n".utf8)); exit(1) }
    }
    static func memory() -> [String: UInt64] {
        var info = task_vm_info_data_t(), count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size/MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        } }
        guard status == KERN_SUCCESS else { return [:] }
        let neural = UInt64(max(0,info.ledger_tag_neural_nofootprint_total))
        return ["phys_footprint_bytes":info.phys_footprint,"neural_nofootprint_bytes":neural,"phys_footprint_plus_neural_bytes":info.phys_footprint+neural]
    }
}
