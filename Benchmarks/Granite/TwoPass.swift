import AVFoundation
import CoreAI
import Darwin
import Foundation

/// Explicit experiment; compile with STTCoreAI sources and MemoryLog.swift.
/// The production recording API continues to use interleaved chunk inference.
@main struct GraniteTwoPassBenchmark {
    struct Boundary { let start: Int64; let end: Int64 }
    static func main() async {
        setbuf(stdout, nil)
        do { try await run() }
        catch { FileHandle.standardError.write(Data("Two-pass benchmark: \(error)\n".utf8)); exit(1) }
    }

    static func audioFile(_ path: String) throws -> AVAudioFile {
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        guard file.processingFormat.sampleRate == 16000, file.processingFormat.channelCount == 1 else {
            throw GraniteError.invalidBundle("benchmark requires mono 16-kHz audio")
        }
        return file
    }
    static func read(_ file: AVAudioFile, _ boundary: Boundary) throws -> [Float] {
        let count = boundary.end - boundary.start
        guard boundary.start >= 0, count >= 320, count <= 960_000, boundary.end <= file.length,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(count)) else {
            throw GraniteError.invalidBundle("invalid audio boundary")
        }
        file.framePosition = boundary.start
        try file.read(into: buffer, frameCount: AVAudioFrameCount(count))
        guard buffer.frameLength == count else { throw GraniteError.invalidBundle("unexpected EOF") }
        return Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(count)))
    }

    static func plan(_ path: String, vad: SileroVAD) async throws -> [Boundary] {
        let reader = try STTAudioFileReader(url: URL(fileURLWithPath: path))
        var chunker = try GraniteChunker(maximumSeconds: 60)
        var result: [Boundary] = []
        try await vad.prepare()
        await vad.reset()
        do {
            while let samples = try reader.read() {
                try Task.checkCancellation()
                chunker.append(samples)
                chunker.appendSpeech(try await vad.analyze(samples, final: false))
                while let chunk = chunker.next() {
                    result.append(Boundary(start: chunk.startSample, end: chunk.startSample + Int64(chunk.samples.count)))
                }
            }
            chunker.appendSpeech(try await vad.analyze([], final: true))
            while let chunk = chunker.next(final: true) {
                result.append(Boundary(start: chunk.startSample, end: chunk.startSample + Int64(chunk.samples.count)))
            }
            await vad.unload()
            return result
        } catch { await vad.unload(); throw error }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        func option(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        guard let model = option("--model"), let audio = option("--audio"), let referencePath = option("--reference"),
              let output = option("--output"), let memoryPath = option("--memory-log") else {
            throw GraniteError.invalidBundle("--model BUNDLE --audio WAV --reference JSON --output JSON --memory-log JSONL [--mode two-pass|interleaved] [--warmup WAV] [--vad BUNDLE] [--active-shapes]")
        }
        let mode = option("--mode") ?? "two-pass"
        guard ["two-pass", "interleaved"].contains(mode) else { throw GraniteError.invalidBundle("invalid mode") }
        let log = try GraniteMemoryLog(path: memoryPath)
        log.record("process.begin")
        let sampler = Task.detached {
            while !Task.isCancelled {
                log.record()
                do { try await Task.sleep(for: .milliseconds(20)) } catch { return }
            }
        }
        defer { sampler.cancel() }
        let reference = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: referencePath))) as! [String: Any]
        let expected = (reference["runs"] as! [[String: Any]])[0]["segments"] as! [[String: Any]]
        var boundaries = expected.map { Boundary(start: ($0["start_sample"] as! NSNumber).int64Value,
                                                  end: ($0["end_sample"] as! NSNumber).int64Value) }
        let file = try audioFile(audio)
        let thermalStart = ProcessInfo.processInfo.thermalState.rawValue
        let totalStart = ProcessInfo.processInfo.systemUptime
        var times: [String: Double] = [:]
        if let vadPath = option("--vad") {
            log.record("vad.begin")
            let begin = ProcessInfo.processInfo.systemUptime
            let vad = try SileroVAD(directory: URL(fileURLWithPath: vadPath), computePolicy: .cpu)
            boundaries = try await plan(audio, vad: vad)
            times["vad_plan"] = ProcessInfo.processInfo.systemUptime - begin
            log.record("vad.end")
        }
        var end: Int64 = 0
        for boundary in boundaries {
            guard boundary.start == end, boundary.end > end, boundary.end - end <= 960_000 else {
                throw GraniteError.invalidBundle("noncontiguous boundaries")
            }
            end = boundary.end
        }
        guard end == file.length else { throw GraniteError.invalidBundle("boundaries omit audio") }
        let runtime = try GraniteTiledTranscriber(bundle: GraniteModelBundle(directory: URL(fileURLWithPath: model)),
            retainAllShapes: !args.contains("--active-shapes"), preparationProgress: { progress in
                if progress.phase == .ready || progress.phase == .retrying {
                    print("Preparation", progress.asset, progress.phase.rawValue, progress.seconds)
                }
            })
        try await runtime.setBenchmarkObserver { log.record($0) }
        let spool = try GraniteEncodedChunkSpool()
        defer { try? spool.remove() }
        var records: [GraniteEncodedChunkSpool.Record] = []
        var segments: [[String: Any]] = []
        var warmRecord: GraniteEncodedChunkSpool.Record?
        var warmupSeconds = 0.0
        func emit(_ transcript: GraniteTranscript, boundary: Boundary) {
            segments.append(["text": transcript.text, "draft": transcript.draft, "token_ids": transcript.tokenIDs,
                             "start_sample": boundary.start, "end_sample": boundary.end])
        }
        do {
            var begin = ProcessInfo.processInfo.systemUptime
            try await runtime.prepare(stage: mode == "two-pass" ? .acoustic : .all)
            times["initial_load"] = ProcessInfo.processInfo.systemUptime - begin
            log.record("initial.prepared")
            if let path = option("--warmup") {
                begin = ProcessInfo.processInfo.systemUptime
                log.record("warmup.first.begin")
                let short = try audioFile(path)
                let pcm = try read(short, Boundary(start: 0, end: short.length))
                if mode == "two-pass" {
                    warmRecord = try spool.append(await runtime.encodeChunk(pcm: pcm), startSample: 0, index: Int.max)
                } else { _ = try await runtime.transcribe(pcm: pcm) }
                warmupSeconds += ProcessInfo.processInfo.systemUptime - begin
                log.record("warmup.first.end")
            }
            begin = ProcessInfo.processInfo.systemUptime
            log.record("pass.first.begin")
            for (index, boundary) in boundaries.enumerated() {
                try Task.checkCancellation()
                let pcm = try read(file, boundary)
                if mode == "two-pass" {
                    let encoded = try await runtime.encodeChunk(pcm: pcm)
                    records.append(try spool.append(encoded, startSample: boundary.start, index: index))
                } else { emit(try await runtime.transcribe(pcm: pcm), boundary: boundary) }
                log.record("pass.first.chunk.\(index).end")
                print("First pass", index + 1, "of", boundaries.count)
            }
            times["first_pass"] = ProcessInfo.processInfo.systemUptime - begin
            log.record("pass.first.end")
            if mode == "two-pass" {
                begin = ProcessInfo.processInfo.systemUptime
                await runtime.unload()
                log.record("acoustic.released")
                try await runtime.prepare(stage: .editor)
                times["stage_switch_and_editor_load"] = ProcessInfo.processInfo.systemUptime - begin
                log.record("editor.prepared")
                if let warmRecord {
                    begin = ProcessInfo.processInfo.systemUptime
                    log.record("warmup.editor.begin")
                    _ = try await runtime.editChunk(spool.read(warmRecord))
                    warmupSeconds += ProcessInfo.processInfo.systemUptime - begin
                    log.record("warmup.editor.end")
                }
                begin = ProcessInfo.processInfo.systemUptime
                log.record("pass.editor.begin")
                for record in records {
                    try Task.checkCancellation()
                    let transcript = try await runtime.editChunk(spool.read(record))
                    emit(transcript, boundary: Boundary(start: record.startSample, end: record.startSample + Int64(record.sampleCount)))
                    log.record("pass.editor.chunk.\(record.index).end")
                    print("Editor pass", record.index + 1, "of", records.count)
                }
                times["editor_pass"] = ProcessInfo.processInfo.systemUptime - begin
                log.record("pass.editor.end")
            }
            begin = ProcessInfo.processInfo.systemUptime
            await runtime.unload()
            times["final_unload"] = ProcessInfo.processInfo.systemUptime - begin
            log.record("runtime.unloaded")
        } catch { await runtime.unload(); throw error }
        let elapsed = ProcessInfo.processInfo.systemUptime - totalStart
        let exact = segments.count == expected.count && zip(segments, expected).allSatisfy { a, b in
            ["text", "draft", "token_ids", "start_sample", "end_sample"].allSatisfy { key in
                guard let x = a[key] as? NSObject, let y = b[key] as? NSObject else { return false }
                return x.isEqual(y)
            }
        }
        times["warmup"] = warmupSeconds
        times["total_including_loads_excluding_warmup"] = elapsed - warmupSeconds
        times["prediction_and_spool"] = times["first_pass", default: 0] + times["editor_pass", default: 0]
        let report: [String: Any] = ["mode": mode, "times": times, "exact_reference_match": exact,
            "spool_bytes": records.reduce(0) { $0 + $1.byteCount }, "segments": segments,
            "consumed_samples": end, "shape_residency": args.contains("--active-shapes") ? "selected" : "all",
            "thermal_start": thermalStart, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
            "memory_bytes": GraniteMemoryLog.snapshot(), "model": model, "audio": audio,
            "reference": referencePath, "vad": option("--vad") ?? "reference-boundary replay",
            "scope": "Fresh-process explicit benchmark. Lossless FP16 spool on local temporary storage. Same chunk context, quantization, graphs and ANE preference. Prediction includes bounded audio reads, spool reads/writes and text decoding. Total includes stage loads, optional VAD planning and final unload; warmups and final diagnostic settle excluded. Separate macOS client/neural counters must not be added as a total-system memory estimate."]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: output))
        try await Task.sleep(for: .seconds(1))
        log.record("runtime.unloaded.settled")
        print("Result", mode, times, "exact", exact)
        guard exact else { throw GraniteError.invalidBundle("reference mismatch; report retained") }
    }
}
