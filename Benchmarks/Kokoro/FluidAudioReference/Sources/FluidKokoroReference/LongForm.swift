import AVFoundation
import CryptoKit
import FluidAudio
import Foundation

enum FluidLongForm {
    static func run(manager: KokoroAneManager, planURL: URL, chunkSet: String, output: URL,
                    version: String, preparation: Double, memory: @Sendable () -> [String: UInt64]) async throws {
        let data = try Data(contentsOf: planURL)
        let plan = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard let chunks = plan?[chunkSet] as? [[String: Any]], !chunks.isEmpty,
              let first = chunks.first?["phonemes"] as? String else { throw NSError(domain: "Invalid long-form plan", code: 1) }
        let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
        let wave = URL(filePath: output.path + ".wav")
        let file = try AVAudioFile(forWriting: wave, settings: format.settings)
        _ = try await manager.synthesizeFromPhonemesDetailed(first, voice: "af_heart", speed: 1)
        var records: [[String: Any]] = [], samples = 0, inference = 0.0
        let start = ProcessInfo.processInfo.systemUptime
        do {
            for (index, chunk) in chunks.enumerated() {
                guard let phonemes = chunk["phonemes"] as? String else { throw NSError(domain: "Missing phonemes", code: 1) }
                let begin = ProcessInfo.processInfo.systemUptime
                let result = try await manager.synthesizeFromPhonemesDetailed(phonemes, voice: "af_heart", speed: 1)
                let elapsed = ProcessInfo.processInfo.systemUptime-begin
                inference += elapsed
                guard !result.samples.isEmpty, result.samples.allSatisfy({ $0.isFinite }) else { throw NSError(domain: "Invalid generated audio", code: 1) }
                let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(result.samples.count))!
                buffer.frameLength = buffer.frameCapacity
                result.samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count) }
                try file.write(from: buffer)
                samples += result.samples.count
                records.append(["index":index,"phonemes":phonemes,"seconds":elapsed,"samples":result.samples.count,
                    "token_durations":result.predictedDurations,"used_fast_vocoder":result.usedFastVocoder,
                    "acoustic_frames":result.acousticFrames,
                    "stages_ms":["albert":result.timings.albert,"postAlbert":result.timings.postAlbert,
                        "alignment":result.timings.alignment,"prosody":result.timings.prosody,
                        "nativeSource":result.timings.nativeSource,"decoder":result.timings.decoder,
                        "generator":result.timings.generator,"noise":result.timings.noise,
                        "vocoder":result.timings.vocoder,"tail":result.timings.tail]])
                if (index+1).isMultiple(of: chunks.count < 50 ? 5 : 25) || index+1 == chunks.count {
                    FileHandle.standardOutput.write(Data("FluidAudio \(index+1)/\(chunks.count), \(Double(samples)/24000)s audio, \(inference)s synthesis\n".utf8))
                }
            }
            try save(completed: true, error: nil)
        } catch { try save(completed: false, error: error.localizedDescription); throw error }
        func save(completed: Bool, error: String?) throws {
            var report: [String: Any] = ["runtime":"FluidAudio","version":version,
                "source_revision":"0c0f113e8db4b862b19a99ce9fd7c9da73324f5f",
                "plan_sha256":SHA256.hash(data: data).map { String(format:"%02x",$0) }.joined(),"chunk_set":chunkSet,
                "completed":completed,"chunks":records,"preparation_seconds":preparation,
                "synthesis_seconds":inference,"wall_seconds_with_wav":ProcessInfo.processInfo.systemUptime-start,
                "audio_seconds":Double(samples)/24000,"rtfx":Double(samples)/24000/max(inference,1e-9),
                "sampled_peak_memory":memory(),"waveform":wave.path]
            if let error { report["error"] = error }
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: output, options: .atomic)
        }
        print("FluidAudio \(Double(samples)/24000)s audio in \(inference)s: \(Double(samples)/24000/inference)x")
    }
}
