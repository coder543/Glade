import AVFoundation
import CoreAI
import Darwin
import Foundation
import os

/// Explicit real-model benchmark of the same runtime and chunker used by Lexeme.
/// Build with the STTCoreAI sources; not part of routine app/unit tests.
@main struct ChunkedNative {
    static let signposter = OSSignposter(subsystem: "Lexeme.GraniteCoreAI", category: "Recording")
    static func memory() -> [String: UInt64] {
        var usage = rusage_info_v6()
        let status = withUnsafeMutablePointer(to: &usage) { pointer in
            pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V6, $0) }
        }
        guard status == 0 else { return [:] }
        return ["client_physical_footprint": usage.ri_phys_footprint,
                "lifetime_max_client_physical_footprint": usage.ri_lifetime_max_phys_footprint,
                "lifetime_max_neural_footprint": usage.ri_lifetime_max_neural_footprint]
    }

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

    static func transcribe(_ path: String, runtime: any GraniteTranscribing, maximum: Double, vad: SileroVAD? = nil,
                           boundaries: [(Int64, Int64)]? = nil) async throws -> [String: Any] {
        let file = try file(path)
        var chunker = try GraniteChunker(maximumSeconds: min(maximum, await runtime.maximumChunkSeconds))
        var segments: [[String: Any]] = []
        var capacityRetries = 0
        await vad?.reset()
        let scope = signposter.beginInterval("Granite recording", id: signposter.makeSignpostID())
        defer { signposter.endInterval("Granite recording", scope) }
        let start = ProcessInfo.processInfo.systemUptime
        func infer(_ chunk: GraniteAudioChunk) async throws {
            let result = try await GraniteChunkInference.transcribe(chunk, runtime: runtime)
            capacityRetries += result.capacityRetries
            for segment in result.segments {
                segments.append(["text": segment.transcript.text, "draft": segment.transcript.draft,
                                 "token_ids": segment.transcript.tokenIDs,
                                 "start_sample": segment.startSample,
                                 "end_sample": segment.startSample + Int64(segment.sampleCount), "seconds": segment.seconds])
            }
        }
        if let boundaries {
            for (start, end) in boundaries {
                guard start == file.framePosition, end > start, end <= file.length, end - start <= 60 * 16000,
                      let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(end - start)) else {
                    throw GraniteError.invalidBundle("invalid benchmark boundaries")
                }
                try file.read(into: buffer, frameCount: AVAudioFrameCount(end - start))
                guard buffer.frameLength == end - start else { throw GraniteError.invalidBundle("unexpected boundary audio EOF") }
                try await infer(.init(samples: Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))), startSample: start))
            }
            guard file.framePosition == file.length else { throw GraniteError.invalidBundle("benchmark boundaries omit audio") }
            return ["text": segments.map { ($0["text"] as! String).trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator: " "),
                    "seconds": ProcessInfo.processInfo.systemUptime - start, "start_uptime": start, "segments": segments,
                    "consumed_samples": file.framePosition, "editor_capacity_retries": capacityRetries]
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
                try await infer(chunk)
                print("Chunk", segments.count, "end", chunker.consumedSamples, "seconds", segments.last!["seconds"]!)
            }
        }
        if let vad { chunker.appendSpeech(try await vad.analyze([], final: true)) }
        while let chunk = chunker.next(final: true) { try await infer(chunk) }
        precondition(chunker.consumedSamples == file.length)
        return ["text": segments.map { ($0["text"] as! String).trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator: " "),
                "seconds": ProcessInfo.processInfo.systemUptime - start, "start_uptime": start, "segments": segments,
                "consumed_samples": chunker.consumedSamples, "editor_capacity_retries": capacityRetries]
    }

    static func run() async throws {
        let args = CommandLine.arguments
        func option(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        let memoryLog = try option("--memory-log").map { try GraniteMemoryLog(path: $0) }
        memoryLog?.record("process.begin")
        let sampler: Task<Void, Never>? = memoryLog.map { log in
            Task.detached {
                while !Task.isCancelled {
                    log.record()
                    do { try await Task.sleep(for: .milliseconds(20)) } catch { return }
                }
            }
        }
        defer { sampler?.cancel() }
        if let asset = option("--probe-asset") {
            guard let memoryLog else { throw GraniteError.invalidBundle("--probe-asset requires --memory-log") }
            try await GraniteAssetMemoryProbe.run(url: URL(fileURLWithPath: asset), log: memoryLog,
                                                  allShapes: !args.contains("--active-shapes"), settle: args.contains("--probe-settle"))
            return
        }
        guard let model = option("--model"), let audio = option("--audio"), let output = option("--output") else {
            print("--model BUNDLE --audio WAV --output JSON [--warmup WAV] [--maximum 60] [--runs 3] [--memory-log JSONL] [--active-shapes] [--trace-delay 12]")
            return
        }
        print("Validate bundle")
        let bundle = try GraniteModelBundle(directory: URL(fileURLWithPath: model))
        if args.contains("--delete-editor-cache") {
            for name in bundle.modelNames where name.hasPrefix("editor_") && name != "editor_head" {
                try AIModelCache.default.deleteEntries(for: bundle.directory.appendingPathComponent(name + ".aimodel").resolvingSymlinksInPath())
            }
            print("Deleted public editor cache entries for", model)
            return
        }
        print("Create runtime")
        let policy = GraniteComputePolicy(rawValue: option("--compute") ?? "ane")!
        let runtime: any GraniteTranscribing = bundle.tiles == nil
            ? try bundle.makeTranscriber(computePolicy: policy)
            : try GraniteTiledTranscriber(bundle: bundle, computePolicy: policy, useComputeStream: option("--editor-dispatch") != "host",
                                           maximumEnqueuedEditorLayers: Int(option("--editor-batch") ?? "40") ?? 40,
                                           maximumEnqueuedEncoderLayers: Int(option("--encoder-batch") ?? "16") ?? 16,
                                           retainAllShapes: !args.contains("--active-shapes"),
                                           preparationProgress: { progress in
                                               if progress.phase == .ready || progress.phase == .retrying {
                                                   print("Preparation", progress.asset, progress.phase.rawValue, progress.seconds)
                                               }
                                           })
        if let memoryLog, let tiled = runtime as? GraniteTiledTranscriber {
            try await tiled.setBenchmarkObserver { memoryLog.record($0) }
        }
        memoryLog?.record("runtime.created")
        let vad = try option("--vad").map { try SileroVAD(directory: URL(fileURLWithPath: $0)) }
        if let layers = option("--rebuild-editor-layers") {
            for item in layers.split(separator: ",") {
                guard let index = Int(item), (0..<40).contains(index), bundle.tiles?.fusedEditor == true else {
                    throw GraniteError.invalidBundle("rebuild requires fused editor indices within 0...39")
                }
                let url = bundle.directory.appendingPathComponent("editor_\(index).aimodel").resolvingSymlinksInPath()
                try AIModelCache.default.deleteEntry(for: url, options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine))
                print("Rebuild cached editor layer", index)
            }
        }
        print("Prepare runtime")
        let begin = ProcessInfo.processInfo.systemUptime
        try await runtime.prepare()
        try await vad?.prepare()
        let load = ProcessInfo.processInfo.systemUptime - begin
        memoryLog?.record("runtime.prepared")
        if args.contains("--inspect-editor") {
            guard let tiled = runtime as? GraniteTiledTranscriber else { throw GraniteError.invalidBundle("inspection requires tiled bundle") }
            let source = try file(audio)
            guard source.length <= 60 * 16_000,
                  let buffer = AVAudioPCMBuffer(pcmFormat: source.processingFormat, frameCapacity: AVAudioFrameCount(source.length)) else {
                throw GraniteError.inputTooLong
            }
            try source.read(into: buffer)
            let pcm = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
            let (multi, pooled, _) = try await tiled.encode(pcm)
            let draft = try await tiled.head("ctc_head", pooled)
            let positions = multi.count / 5 + GraniteCTC.editSlots(draft, blank: bundle.blank, minimum: bundle.minimumEditLength).count
            let report: [String: Any] = ["audio_positions": multi.count / 5, "draft_tokens": draft.count, "editor_positions": positions]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: URL(fileURLWithPath: output))
            print(report)
            await runtime.unload()
            return
        }
        if let referencePath = option("--transition-reference") {
            guard let tiled = runtime as? GraniteTiledTranscriber, bundle.tiles?.fusedEditor == true else {
                throw GraniteError.invalidBundle("transition check requires a fused tiled bundle")
            }
            let source = try file(audio)
            guard source.length >= 80 * 16_000,
                  let buffer = AVAudioPCMBuffer(pcmFormat: source.processingFormat, frameCapacity: 80 * 16_000) else {
                throw GraniteError.invalidBundle("transition check needs at least 80 seconds of audio")
            }
            try source.read(into: buffer, frameCount: 80 * 16_000)
            let long = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
            let short = Array(long.prefix(20 * 16_000))
            let (_, pooled, _) = try await tiled.encode(long)
            let draft = try await tiled.head("ctc_head", pooled)
            let positions = long.count / 1600 + GraniteCTC.editSlots(draft, blank: bundle.blank, minimum: bundle.minimumEditLength).count
            guard positions > bundle.tiles!.query else { throw GraniteError.invalidBundle("fixture did not exercise long-context fallback") }
            let first = try await runtime.transcribe(pcm: short)
            let fallback = try await runtime.transcribe(pcm: long)
            let last = try await runtime.transcribe(pcm: short)
            await runtime.unload()
            let reference = try GraniteModelBundle(directory: URL(fileURLWithPath: referencePath)).makeTranscriber()
            let expected = try await reference.transcribe(pcm: long)
            await reference.unload()
            let matches = first.tokenIDs == last.tokenIDs && fallback.tokenIDs == expected.tokenIDs
            let report: [String: Any] = ["short_long_short_tokens_match": first.tokenIDs == last.tokenIDs,
                "fallback_matches_unfused_tokens": fallback.tokenIDs == expected.tokenIDs,
                "long_editor_positions": positions, "short_text": first.text, "long_text": fallback.text,
                "scope": "Real 20s/80s/20s audio on one fused runtime; verifies switching out and back, then compares the full 80s context with the original unfused runtime. Not a throughput benchmark."]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]).write(to: URL(fileURLWithPath: output))
            guard matches else { throw GraniteError.invalidBundle("editor transition token mismatch") }
            print("Editor transitions passed", positions, "positions")
            return
        }
        if let warmup = option("--warmup") {
            memoryLog?.record("warmup.begin")
            let result = try await transcribe(warmup, runtime: runtime, maximum: 60, vad: vad)
            memoryLog?.record("warmup.end")
            print("Warmup", result["text"]!)
        }
        if let delay = option("--trace-delay").flatMap(Double.init) {
            print("Trace ready pid", getpid())
            try await Task.sleep(for: .seconds(delay))
        }
        var runs: [[String: Any]] = []
        var boundaries: [(Int64, Int64)]?
        if let path = option("--boundaries-from") {
            let report = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
            let segments = (report["runs"] as! [[String: Any]])[0]["segments"] as! [[String: Any]]
            boundaries = segments.map { (($0["start_sample"] as! NSNumber).int64Value, ($0["end_sample"] as! NSNumber).int64Value) }
        }
        let compareEncoder = args.contains("--compare-encoder-shapes")
        let encoderModes = [true, false, false, true, true, false]
        if compareEncoder {
            guard bundle.specializedEncoderTiles, boundaries == nil else {
                throw GraniteError.invalidBundle("encoder comparison requires shared shapes and normal chunking")
            }
            print("Warm all encoder shapes on the full recording")
            _ = try await transcribe(audio, runtime: runtime, maximum: Double(option("--maximum") ?? "60") ?? 60, vad: vad)
        }
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        let count = compareEncoder ? encoderModes.count : max(1, Int(option("--runs") ?? "3") ?? 3)
        for i in 0..<count {
            if compareEncoder, let tiled = runtime as? GraniteTiledTranscriber {
                try await tiled.setBenchmarkMaximumEncoderShape(encoderModes[i])
                if let warmup = option("--warmup") {
                    _ = try await transcribe(warmup, runtime: runtime, maximum: 60, vad: vad)
                }
            }
            if let tiled = runtime as? GraniteTiledTranscriber { await tiled.resetShapeCounts() }
            let runThermal = ProcessInfo.processInfo.thermalState.rawValue
            memoryLog?.record("run.\(i).begin")
            runs.append(try await transcribe(audio, runtime: runtime, maximum: Double(option("--maximum") ?? "60") ?? 60, vad: vad, boundaries: boundaries))
            memoryLog?.record("run.\(i).end")
            runs[runs.count - 1]["thermal_start"] = runThermal
            runs[runs.count - 1]["thermal_end"] = ProcessInfo.processInfo.thermalState.rawValue
            if compareEncoder { runs[runs.count - 1]["encoder_shape_mode"] = encoderModes[i] ? "fixed" : "selected" }
            if let tiled = runtime as? GraniteTiledTranscriber {
                runs[runs.count - 1]["editor_shape_counts"] = await tiled.editorShapeCounts.reduce(into: [String: Int]()) { $0[String($1.key)] = $1.value }
                runs[runs.count - 1]["encoder_shape_counts"] = await tiled.encoderShapeCounts.reduce(into: [String: Int]()) { $0[String($1.key)] = $1.value }
            }
            print("Run", i + 1, runs.last!["seconds"]!)
            let report: [String: Any] = ["runtime": "Core AI production runtime and chunker", "model": model,
                "compute_policy": policy.rawValue, "editor_dispatch": option("--editor-dispatch") ?? "stream-when-single-tile", "vad": option("--vad") ?? "none", "audio_seconds": Double(try file(audio).length) / 16_000, "load_seconds": load, "runs": runs,
                "fused_editor": bundle.tiles?.fusedEditor ?? false,
                "fused_editor_only": bundle.tiles?.fusedEditorOnly ?? false, "editor_capacity": bundle.editorPositions,
                "editor_position_buckets": bundle.editorPositionBuckets,
                "encoder_tile_buckets": bundle.tiles?.encoderBuckets ?? [],
                "encoder_shape_comparison": compareEncoder,
                "shape_residency": args.contains("--active-shapes") ? "selected" : "all",
                "memory_log": option("--memory-log") ?? "none",
                "maximum_enqueued_editor_layers": Int(option("--editor-batch") ?? "40") ?? 40,
                "maximum_enqueued_encoder_layers": Int(option("--encoder-batch") ?? "16") ?? 16,
                "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "memory_bytes": memory(),
                "scope": "Includes bounded WAV reads, pause search, feature extraction, inference, decoding and text assembly; excludes model load and warmup. Memory is proc_pid_rusage V6 attribution; lifetime peaks include preparation and warmup, not total system memory."]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: output))
        }
        if option("--trace-delay") != nil { try await Task.sleep(for: .seconds(2)) }
        await runtime.unload()
        await vad?.unload()
        memoryLog?.record("runtime.unloaded")
        if memoryLog != nil {
            try await Task.sleep(for: .seconds(1))
            memoryLog?.record("runtime.unloaded.settled")
        }
    }
}
