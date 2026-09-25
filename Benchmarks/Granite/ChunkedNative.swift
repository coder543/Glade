import AVFoundation
import CoreAI
import Darwin
import Foundation
import os

/// Explicit real-model benchmark of the same runtime and chunker used by Lexeme.
/// Build with the GraniteCoreAI sources; not part of routine app/unit tests.
@main struct ChunkedNative {
    static let signposter = OSSignposter(subsystem: "Lexeme.GraniteCoreAI", category: "Recording")

    static func main() async {
        setbuf(stdout, nil)
        do { try await run() }
        catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1) }
    }

    static func file(_ path: String) throws -> AVAudioFile {
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        guard file.processingFormat.channelCount == 1, file.processingFormat.sampleRate == 16_000 else {
            throw GraniteError.invalidBundle("benchmark requires mono 16 kHz audio")
        }
        return file
    }

    static func transcribe(_ path: String, runtime: any GraniteTranscribing, maximum: Double, vad: SileroVAD? = nil) async throws -> [String: Any] {
        let file = try file(path)
        var chunker = try GraniteChunker(maximumSeconds: min(maximum, await runtime.maximumChunkSeconds))
        var segments: [[String: Any]] = []
        await vad?.reset()
        let scope = signposter.beginInterval("Granite recording", id: signposter.makeSignpostID())
        defer { signposter.endInterval("Granite recording", scope) }
        let start = ProcessInfo.processInfo.systemUptime
        func infer(_ chunk: GraniteAudioChunk) async throws -> [String: Any] {
            let begin = ProcessInfo.processInfo.systemUptime
            let output = try await runtime.transcribe(pcm: chunk.samples)
            return ["text": output.text, "draft": output.draft, "start_sample": chunk.startSample,
                    "end_sample": chunk.startSample + Int64(chunk.samples.count),
                    "seconds": ProcessInfo.processInfo.systemUptime - begin]
        }
        while file.framePosition < file.length {
            let count = AVAudioFrameCount(min(15 * 16_000, file.length - file.framePosition))
            guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: count) else {
                throw GraniteError.invalidBundle("audio buffer allocation")
            }
            try file.read(into: buffer, frameCount: count)
            guard buffer.frameLength > 0 else { throw GraniteError.invalidBundle("unexpected audio EOF") }
            let samples = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
            chunker.append(samples)
            if let vad { chunker.appendSpeech(try await vad.analyze(samples, final: false)) }
            while let chunk = chunker.next() {
                segments.append(try await infer(chunk))
                print("Chunk", segments.count, "end", chunker.consumedSamples, "seconds", segments.last!["seconds"]!)
            }
        }
        if let vad { chunker.appendSpeech(try await vad.analyze([], final: true)) }
        while let chunk = chunker.next(final: true) { segments.append(try await infer(chunk)) }
        precondition(chunker.consumedSamples == file.length)
        return ["text": segments.map { ($0["text"] as! String).trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator: " "),
                "seconds": ProcessInfo.processInfo.systemUptime - start, "segments": segments,
                "consumed_samples": chunker.consumedSamples]
    }

    static func run() async throws {
        let args = CommandLine.arguments
        func option(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        guard let model = option("--model"), let audio = option("--audio"), let output = option("--output") else {
            print("--model BUNDLE --audio WAV --output JSON [--warmup WAV] [--maximum 60] [--runs 3] [--trace-delay 12]")
            return
        }
        print("Validate bundle")
        let bundle = try GraniteModelBundle(directory: URL(fileURLWithPath: model))
        print("Create runtime")
        let policy = GraniteComputePolicy(rawValue: option("--compute") ?? "ane")!
        let runtime = try bundle.makeTranscriber(computePolicy: policy)
        let vad = try option("--vad").map { try SileroVAD(directory: URL(fileURLWithPath: $0)) }
        print("Prepare runtime")
        let begin = ProcessInfo.processInfo.systemUptime
        try await runtime.prepare()
        try await vad?.prepare()
        let load = ProcessInfo.processInfo.systemUptime - begin
        if let warmup = option("--warmup") {
            let result = try await transcribe(warmup, runtime: runtime, maximum: 60, vad: vad)
            print("Warmup", result["text"]!)
        }
        if let delay = option("--trace-delay").flatMap(Double.init) {
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(delay))
        }
        var runs: [[String: Any]] = []
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        for i in 0..<max(1, Int(option("--runs") ?? "3") ?? 3) {
            runs.append(try await transcribe(audio, runtime: runtime, maximum: Double(option("--maximum") ?? "60") ?? 60, vad: vad))
            print("Run", i + 1, runs.last!["seconds"]!)
            let report: [String: Any] = ["runtime": "Core AI production runtime and chunker", "model": model,
                "compute_policy": policy.rawValue, "vad": option("--vad") ?? "none", "audio_seconds": Double(try file(audio).length) / 16_000, "load_seconds": load, "runs": runs,
                "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "scope": "Includes bounded WAV reads, pause search, feature extraction, inference, decoding and text assembly; excludes model load and warmup."]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: output))
        }
        if option("--trace-delay") != nil { try await Task.sleep(for: .seconds(2)) }
        await runtime.unload()
        await vad?.unload()
    }
}
