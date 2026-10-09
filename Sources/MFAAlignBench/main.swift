import Darwin
import Foundation
import Glade

@main struct MFAAlignmentBenchmark {
    struct Input: Decodable { let id: String; let audio: String; let text: String }
    struct NativeInput: Decodable { let id: String; let words: [STTWordTiming] }
    static func main() async {
        do {
            let args = CommandLine.arguments
            func option(_ key: String) -> String? {
                guard let index = args.firstIndex(of: key), index + 1 < args.count else { return nil }
                return args[index + 1]
            }
            guard let model = option("--model"), let corpus = option("--corpus"), let output = option("--output") else {
                throw GraniteError.invalidBundle("mfa-align-bench --model DIR --corpus JSON --output JSON [--runs 3]")
            }
            let runs = Int(option("--runs") ?? "3") ?? 3
            let inputs = try JSONDecoder().decode([Input].self, from: Data(contentsOf: URL(filePath: corpus)))
            let bundle = try MFAForcedAlignerBundle(directory: URL(filePath: model))
            let aligner = MFAForcedAligner(bundle: bundle)
            let loadStart = ProcessInfo.processInfo.systemUptime
            try await aligner.prepare()
            let load = ProcessInfo.processInfo.systemUptime - loadStart
            let native = try option("--native-timings").map {
                try Dictionary(uniqueKeysWithValues: JSONDecoder().decode([NativeInput].self,
                    from: Data(contentsOf: URL(filePath: $0))).map { ($0.id, $0.words) })
            }
            var rows: [[String: Any]] = [], liveRows: [[String: Any]] = []
            for input in inputs {
                let reader = try STTAudioFileReader(url: URL(filePath: input.audio))
                var pcm: [Float] = []
                while let part = try reader.read() { pcm += part }
                var times: [Double] = [], words: [STTWordTiming] = [], sourceEnd = 0
                for _ in 0..<runs {
                    let begin = ProcessInfo.processInfo.systemUptime
                    if args.contains("--prefix") {
                        let prefix = try await aligner.alignedPrefix(pcm: pcm, transcript: input.text)
                        words = prefix.words; sourceEnd = prefix.sourceEndUTF16
                    } else { words = try await aligner.wordTimings(pcm: pcm, transcript: input.text) }
                    times.append(ProcessInfo.processInfo.systemUptime - begin)
                }
                rows.append(["id": input.id, "seconds": times, "audio_seconds": Double(pcm.count) / 16000,
                    "source_end_utf16": sourceEnd,
                    "words": words.map { ["text": $0.text, "start": $0.startSeconds, "end": $0.endSeconds] }])
                print(input.id, times)
                if let source = native?[input.id] {
                    let live = try STTLiveWordAligner(aligner: aligner)
                    var sample = 0, updates: [Double] = [], result: [STTWordTiming] = []
                    while sample < pcm.count {
                        let end = min(pcm.count, sample + 17920)
                        try await live.append(pcm: Array(pcm[sample..<end])); sample = end
                        let prefix = source.prefix { $0.endSeconds <= Double(end) / 16000 + 0.00001 }
                        let start = ProcessInfo.processInfo.systemUptime
                        result = try await live.align(words: Array(prefix))
                        updates.append(ProcessInfo.processInfo.systemUptime - start)
                    }
                    liveRows.append(["id": input.id, "seconds": updates,
                        "words": result.map { ["text": $0.text, "start": $0.startSeconds, "end": $0.endSeconds] }])
                }
            }
            await aligner.unload()
            let report: [String: Any] = ["model_version": bundle.version, "load_seconds": load, "clips": rows, "live": liveRows]
            try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys, .prettyPrinted])
                .write(to: URL(filePath: output), options: .atomic)
        } catch { FileHandle.standardError.write(Data("\(error)\n".utf8)); exit(1) }
    }
}
