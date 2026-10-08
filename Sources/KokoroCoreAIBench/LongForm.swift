import AVFoundation
import CryptoKit
import Foundation
import STTCoreAI

enum KokoroLongForm {
    static func run(synth: KokoroSynthesizer, planURL: URL, output: URL, preparation: Double,
                    batchSize: Int,
                    memory: @Sendable () -> [String: UInt64]) async throws {
        let data = try Data(contentsOf: planURL)
        let plan = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        guard let chunks = plan?["chunks"] as? [[String: Any]], !chunks.isEmpty,
              let first = chunks.first?["phonemes"] as? String else { throw KokoroError.invalidBundle("invalid long-form plan") }
        let format = AVAudioFormat(standardFormatWithSampleRate: 24000, channels: 1)!
        let waveURL = URL(filePath: output.path + ".wav")
        let file = try AVAudioFile(forWriting: waveURL, settings: format.settings)
        // Warm the graph, while keeping exactly the same real phonemes as the timed pass.
        _ = try await render(first, synth: synth, seed: 42)
        var records: [[String: Any]] = [], samples = 0, inference = 0.0
        let start = ProcessInfo.processInfo.systemUptime
        do {
            for index in stride(from: 0, to: chunks.count, by: batchSize) {
                let end = min(chunks.count, index+batchSize)
                let phonemes = try chunks[index..<end].map { chunk in
                    guard let text = chunk["phonemes"] as? String else { throw KokoroError.invalidBundle("missing chunk phonemes") }
                    return text
                }
                let begin = ProcessInfo.processInfo.systemUptime
                let rendered: [(String, KokoroSynthesis)]
                if batchSize == 1 {
                    rendered = try await render(phonemes[0], synth: synth, seed: UInt64(42+index))
                } else {
                    let results = try await synth.synthesizeBatch(phonemes: phonemes, seed: UInt64(42+index))
                    rendered = Array(zip(phonemes, results))
                }
                let elapsed = ProcessInfo.processInfo.systemUptime-begin
                inference += elapsed
                for (ps, result) in rendered {
                    try KokoroBenchmark.writeBuffer(result.pcm, to: file, format: format)
                    samples += result.pcm.count
                    records.append(["index":index,"phonemes":ps,"samples":result.pcm.count,"token_durations":result.tokenDurations])
                }
                if end/25 != index/25 || end == chunks.count {
                    FileHandle.standardOutput.write(Data("Core AI \(end)/\(chunks.count), \(Double(samples)/24000)s audio, \(inference)s synthesis\n".utf8))
                }
            }
            try save(records, samples: samples, inference: inference, wall: ProcessInfo.processInfo.systemUptime-start,
                     preparation: preparation, batchSize: batchSize, planData: data, completed: true, error: nil, memory: memory(), to: output, waveform: waveURL)
        } catch {
            try save(records, samples: samples, inference: inference, wall: ProcessInfo.processInfo.systemUptime-start,
                     preparation: preparation, batchSize: batchSize, planData: data, completed: false, error: error.localizedDescription, memory: memory(), to: output, waveform: waveURL)
            throw error
        }
        print("Core AI \(Double(samples)/24000)s audio in \(inference)s: \(Double(samples)/24000/inference)x")
    }

    private static func render(_ phonemes: String, synth: KokoroSynthesizer, seed: UInt64) async throws -> [(String, KokoroSynthesis)] {
        do { return [(phonemes, try await synth.synthesize(phonemes: phonemes, seed: seed))] }
        catch KokoroError.audioTooLong {
            let scalars = Array(phonemes.unicodeScalars)
            let cuts = scalars.indices.filter { Character(scalars[$0]).isWhitespace && $0 > 0 && $0+1 < scalars.count }
            guard let cut = cuts.min(by: { abs($0-scalars.count/2) < abs($1-scalars.count/2) }) else { throw KokoroError.audioTooLong }
            let left = String(String.UnicodeScalarView(scalars[..<cut]))
            let right = String(String.UnicodeScalarView(scalars[(cut+1)...]))
            let a = try await render(left, synth: synth, seed: seed)
            let b = try await render(right, synth: synth, seed: seed+1)
            return a+b
        }
    }

    private static func save(_ records: [[String: Any]], samples: Int, inference: Double, wall: Double,
                             preparation: Double, batchSize: Int, planData: Data, completed: Bool, error: String?, memory: [String: UInt64],
                             to url: URL, waveform: URL) throws {
        var report: [String: Any] = ["runtime":"Core AI", "completed":completed,"chunks":records,"vocoder_batch_size":batchSize,
            "plan_sha256":SHA256.hash(data: planData).map { String(format:"%02x",$0) }.joined(),
            "preparation_seconds":preparation,"synthesis_seconds":inference,"wall_seconds_with_wav":wall,
            "audio_seconds":Double(samples)/24000,"rtfx":Double(samples)/24000/max(inference,1e-9),
            "sampled_peak_memory":memory,"waveform":waveform.path]
        if let error { report["error"] = error }
        try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys,.prettyPrinted]).write(to: url, options: .atomic)
    }
}
