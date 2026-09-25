import Accelerate
import AVFoundation
import CoreAI
import Darwin
import Foundation
import os
import Synchronization

// Experimental whole-recording runtime. Compile with the GraniteCoreAI sources.
// Tiles bound individual operations; every editor query still sees every key.
private typealias Tensor = GraniteTileTensor
private typealias AttentionMerger = GraniteAttentionMerger

private func processFootprint() -> UInt64 {
    var usage = rusage_info_v0()
    let status = withUnsafeMutablePointer(to: &usage) { pointer in
        pointer.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { proc_pid_rusage(getpid(), RUSAGE_INFO_V0, $0) }
    }
    return status == 0 ? usage.ri_phys_footprint : 0
}

private actor TiledRuntime {
    let root: URL
    let metadata: [String: Any]
    let encoderWidth: Int
    let halo: Int
    let projectorWidth: Int
    let queryWidth: Int
    let keyWidth: Int
    let splitEditorAssets: Bool
    let decoder: GraniteTokenDecoder
    let embeddings: Data
    var functions: [String: InferenceFunction] = [:]
    var memory: [[String: Any]] = []
    var cacheRebuilds = 0
    let signposter = OSSignposter(subsystem: "Lexeme.GraniteCoreAI", category: "Tiled")

    init(root: URL) throws {
        self.root = root
        metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("metadata.json"))) as! [String: Any]
        guard metadata["layout"] as? String == "tiled-v1" else { throw GraniteError.invalidBundle("expected tiled-v1") }
        encoderWidth = metadata["encoder_tile"] as! Int
        halo = metadata["encoder_halo"] as! Int
        projectorWidth = metadata["encoder_frames"] as! Int
        queryWidth = metadata["query_tile"] as! Int
        keyWidth = metadata["key_tile"] as! Int
        splitEditorAssets = metadata["split_editor_assets"] as? Bool ?? false
        guard encoderWidth > 2 * halo, halo == 200, (encoderWidth - 2 * halo) % 200 == 0,
              projectorWidth % 15 == 0 else { throw GraniteError.invalidBundle("invalid tile boundaries") }
        decoder = try GraniteTokenDecoder(data: Data(contentsOf: root.appendingPathComponent("tokenizer.json")))
        embeddings = try Data(contentsOf: root.appendingPathComponent("embeddings.f16"), options: .mappedIfSafe)
        guard embeddings.count == 100352 * 2048 * 2 else { throw GraniteError.invalidBundle("embedding size") }
    }

    func checkMemory(_ phase: String) throws {
        let free = (try FileManager.default.attributesOfFileSystem(forPath: "/")[.systemFreeSize] as? NSNumber)?.uint64Value ?? 0
        let footprint = processFootprint()
        memory.append(["phase": phase, "footprint_bytes": footprint, "local_free_bytes": free])
        guard footprint < 4 * 1024 * 1024 * 1024, free > 4 * 1024 * 1024 * 1024 else {
            try JSONSerialization.data(withJSONObject: memory, options: [.prettyPrinted])
                .write(to: root.deletingLastPathComponent().appendingPathComponent("swift-tiled-memory-stop.json"))
            throw GraniteError.stageFailed(phase, "memory or free-space guard")
        }
    }

    func prepare() async throws {
        let editors = (0..<40).flatMap { i in
            splitEditorAssets ? ["editor_\(i)_project", "editor_\(i)_finish"] : ["editor_\(i)"]
        }
        let names = (0..<16).map { "encoder_\($0)" } + ["ctc_head", "projector", "attention"] + editors + ["editor_head"]
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        for name in names {
            let url = root.appendingPathComponent(name + ".aimodel").resolvingSymlinksInPath()
            let start = ProcessInfo.processInfo.systemUptime
            let model: AIModel
            do { model = try await AIModel(contentsOf: url, options: options) }
            catch {
                try AIModelCache.default.deleteEntry(for: url, options: options)
                cacheRebuilds += 1
                model = try await AIModel(contentsOf: url, options: options)
            }
            for entry in model.functionNames { functions[name + "/" + entry] = try model.loadFunction(named: entry)! }
            try checkMemory("prepare " + name)
            print("Prepared", name, ProcessInfo.processInfo.systemUptime - start, "client GB", Double(processFootprint()) / 1e9)
        }
    }

    func run(_ name: String, _ inputs: [String: NDArray], entry: String = "main") async throws -> [String: Tensor] {
        try Task.checkCancellation()
        let interval = signposter.beginInterval("Granite tile", id: signposter.makeSignpostID(), "\(name, privacy: .public)/\(entry, privacy: .public)")
        defer { signposter.endInterval("Granite tile", interval) }
        let key = splitEditorAssets && name.hasPrefix("editor_") && name != "editor_head"
            ? name + "_" + entry + "/main" : name + "/" + entry
        let fn = functions[key]!
        var result = try await fn.run(inputs: inputs)
        var outputs: [String: Tensor] = [:]
        for key in fn.descriptor.outputNames {
            guard let value = result.remove(key)?.ndArray else { throw GraniteError.missingOutput(key) }
            outputs[key] = Tensor(value)
        }
        return outputs
    }

    func head(_ name: String, _ hidden: Tensor) async throws -> [Int] {
        var ids: [Int] = []
        for left in stride(from: 0, to: hidden.count, by: 32) {
            let result = try await run(name, ["hidden": hidden.tile(left, 32).array()])
            let winners = try GraniteCTC.winners(scores: result["scores"]!.values, indices: result["indices"]!.values,
                positions: 32, partitionSize: 2048, vocabularySize: 100352)
            ids.append(contentsOf: winners.prefix(min(32, hidden.count - left)))
        }
        return GraniteCTC.collapse(ids, blank: 100257)
    }

    func encode(_ pcm: [Float]) async throws -> (Tensor, Tensor, [String: Double]) {
        var phase = ProcessInfo.processInfo.systemUptime
        let mel = try GraniteFeatures().extract(pcm)
        let frames = mel.count / 160
        guard frames > 0 else { throw GraniteError.invalidBundle("empty audio") }
        var hidden = Tensor(160, frames)
        for c in 0..<160 { for t in 0..<frames { hidden.values[c * frames + t] = Float16(mel[t * 160 + c]) } }
        var stats = ["features": ProcessInfo.processInfo.systemUptime - phase]
        phase = ProcessInfo.processInfo.systemUptime
        let interior = encoderWidth - 2 * halo
        var importance = Tensor(1, frames)
        var multi = Tensor(4096, frames)
        var pooled = Tensor(1024, (frames + 3) / 4)
        for layer in 0..<16 {
            var next = Tensor(1024, frames)
            for left in stride(from: 0, to: frames, by: interior) {
                let count = min(interior, frames - left)
                var valid = Tensor(1, encoderWidth)
                var mask = Tensor(encoderWidth, 200)
                for i in 0..<encoderWidth {
                    valid.values[i] = (0..<frames).contains(left - halo + i) ? 1 : 0
                    if valid.values[i] == 0 {
                        for j in 0..<200 { mask.values[i * 200 + j] = -40000 }
                    }
                }
                let outputs = try await run("encoder_\(layer)", ["hidden": hidden.tile(left - halo, encoderWidth).array(),
                    "mask": mask.array(shape: [encoderWidth / 200, 200, 1, 200]), "valid": valid.array(),
                    "importance": importance.tile(left - halo, encoderWidth).array()])
                next.copy(outputs["output"]!, from: halo, to: left, count: count)
                if layer == 7 { importance.copy(outputs["aux"]!, from: halo, to: left, count: count) }
                if layer == 15 { pooled.copy(outputs["aux"]!, from: halo / 4, to: left / 4, count: (count + 3) / 4) }
            }
            hidden = next
            if layer % 4 == 3 { multi.copy(hidden, to: 0, count: frames, channelOffset: (layer / 4) * 1024) }
            try checkMemory("encoder \(layer + 1)")
            print("Encoder", layer + 1, "elapsed", ProcessInfo.processInfo.systemUptime - phase, "client GB", Double(processFootprint()) / 1e9)
        }
        stats["encoder"] = ProcessInfo.processInfo.systemUptime - phase
        return (multi, pooled, stats)
    }

    func project(_ multi: Tensor) async throws -> Tensor {
        let frames = multi.count
        var audio = Tensor(2048, frames / 5)
        for left in stride(from: 0, to: frames, by: projectorWidth) {
            var valid = Tensor(1, projectorWidth)
            for i in 0..<projectorWidth where left + i < frames { valid.values[i] = 1 }
            let outputs = try await run("projector", ["multi": multi.tile(left, projectorWidth).array(), "valid": valid.array()])
            let count = min(projectorWidth / 5, audio.count - left / 5)
            audio.copy(outputs["output"]!, to: left / 5, count: count)
        }
        return audio
    }

    func edit(_ initial: Tensor) async throws -> (Tensor, [Double], [[String: Double]]) {
        let length = initial.count
        var hidden = initial
        var cosine = Tensor(128, length), sine = Tensor(128, length)
        for c in 0..<128 {
            let frequency = pow(Float(10000), -Float(2 * (c % 64)) / 128)
            for t in 0..<length {
                cosine.values[c * length + t] = Float16(cos(Float(t) * frequency))
                sine.values[c * length + t] = Float16(sin(Float(t) * frequency))
            }
        }
        var times: [Double] = []
        var components: [[String: Double]] = []
        for layer in 0..<40 {
            let start = ProcessInfo.processInfo.systemUptime
            var attentionSeconds = 0.0, mergeSeconds = 0.0, finishSeconds = 0.0
            var query = Tensor(2048, length), key = Tensor(512, length), value = Tensor(512, length)
            for left in stride(from: 0, to: length, by: queryWidth) {
                let outputs = try await run("editor_\(layer)", ["hidden": hidden.tile(left, queryWidth).array(),
                    "cos": cosine.tile(left, queryWidth).array(), "sin": sine.tile(left, queryWidth).array()], entry: "project")
                let count = min(queryWidth, length - left)
                query.copy(outputs["query"]!, to: left, count: count)
                key.copy(outputs["key"]!, to: left, count: count)
                value.copy(outputs["value"]!, to: left, count: count)
            }
            let projectSeconds = ProcessInfo.processInfo.systemUptime - start
            var keys: [[String: NDArray]] = []
            for left in stride(from: 0, to: length, by: keyWidth) {
                var mask = Tensor(keyWidth, 1)
                for i in min(keyWidth, length - left)..<keyWidth { mask.values[i] = -40000 }
                keys.append(["key": key.tile(left, keyWidth).array(), "value": value.tile(left, keyWidth).array(), "mask": mask.array()])
            }
            var next = Tensor(2048, length)
            for left in stride(from: 0, to: length, by: queryWidth) {
                let queryArray = query.tile(left, queryWidth).array()
                var merger = AttentionMerger(width: queryWidth)
                for var inputs in keys {
                    inputs["query"] = queryArray
                    let callStart = ProcessInfo.processInfo.systemUptime
                    let output = try await run("attention", inputs)
                    let mergeStart = ProcessInfo.processInfo.systemUptime
                    attentionSeconds += mergeStart - callStart
                    merger.add(mean: output["output"]!.values, maximum: output["maximum"]!.values, mass: output["mass"]!.values)
                    mergeSeconds += ProcessInfo.processInfo.systemUptime - mergeStart
                }
                let finishStart = ProcessInfo.processInfo.systemUptime
                let attended = Tensor(merger.mean.map(Float16.init), 2048, queryWidth)
                let outputs = try await run("editor_\(layer)", ["hidden": hidden.tile(left, queryWidth).array(),
                    "attended": attended.array()], entry: "finish")
                next.copy(outputs["output"]!, to: left, count: min(queryWidth, length - left))
                finishSeconds += ProcessInfo.processInfo.systemUptime - finishStart
            }
            guard next.values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
            hidden = next
            times.append(ProcessInfo.processInfo.systemUptime - start)
            components.append(["project": projectSeconds, "attention_calls_and_readback": attentionSeconds,
                               "host_softmax_merge": mergeSeconds, "finish": finishSeconds,
                               "other": times.last! - projectSeconds - attentionSeconds - mergeSeconds - finishSeconds])
            try checkMemory("editor \(layer + 1)")
            print("Editor", layer + 1, "positions", length, "seconds", times.last!, "client GB", Double(processFootprint()) / 1e9)
        }
        return (hidden, times, components)
    }

    func transcribe(_ pcm: [Float], inputOutput: URL? = nil, inputOnly: Bool = false,
                    allowContextExtrapolation: Bool = false) async throws -> Data {
        let start = ProcessInfo.processInfo.systemUptime
        var (multi, pooled, stats) = try await encode(pcm)
        let frames = multi.count
        var phase = ProcessInfo.processInfo.systemUptime
        let ctc = try await head("ctc_head", pooled)
        pooled = Tensor(0, 0)
        let draft = try decoder.decode(ctc)
        print("Draft", draft)
        stats["ctc_head"] = ProcessInfo.processInfo.systemUptime - phase
        phase = ProcessInfo.processInfo.systemUptime
        var audio = try await project(multi)
        multi = Tensor(0, 0)
        stats["projector"] = ProcessInfo.processInfo.systemUptime - phase
        phase = ProcessInfo.processInfo.systemUptime
        let audioCount = audio.count
        let slots = GraniteCTC.editSlots(ctc, blank: 100257)
        var input = Tensor(2048, audioCount + slots.count)
        input.copy(audio, to: 0, count: audioCount)
        audio = Tensor(0, 0)
        embeddings.withUnsafeBytes { raw in
            let table = raw.bindMemory(to: Float16.self)
            for c in 0..<2048 { for (t, token) in slots.enumerated() {
                input.values[c * input.count + audioCount + t] = table[token * 2048 + c] * 12
            } }
        }
        if let inputOutput {
            try FileManager.default.createDirectory(at: inputOutput, withIntermediateDirectories: true)
            try input.values.withUnsafeBytes { try Data($0).write(to: inputOutput.appendingPathComponent("editor-input.f16")) }
            try JSONSerialization.data(withJSONObject: ["positions": input.count, "channels": 2048,
                "audio_positions": audioCount, "ctc_tokens": ctc, "draft": draft], options: [.prettyPrinted])
                .write(to: inputOutput.appendingPathComponent("input.json"))
            if inputOnly {
                return try JSONSerialization.data(withJSONObject: ["text": "", "draft": draft,
                    "diagnostic_only": true, "editor_executed": false, "seconds": ProcessInfo.processInfo.systemUptime - start])
            }
        }
        guard input.count <= 4096 || allowContextExtrapolation else {
            throw GraniteError.stageFailed("editor context",
                "\(input.count) positions exceed the configured 4096. Use reviewed --segments; --allow-context-extrapolation reproduces the failed whole-context experiment only.")
        }
        let (output, times, components) = try await edit(input)
        stats["editor"] = ProcessInfo.processInfo.systemUptime - phase
        phase = ProcessInfo.processInfo.systemUptime
        let tokens = try await head("editor_head", output.tile(audioCount, slots.count))
        stats["editor_head"] = ProcessInfo.processInfo.systemUptime - phase
        let text = try decoder.decode(tokens)
        let report: [String: Any] = ["text": text, "draft": draft, "token_ids": tokens, "ctc_tokens": ctc,
            "frames": frames, "audio_positions": audioCount, "editor_positions": output.count,
            "configured_editor_positions": 4096, "exceeds_configured_editor_context": output.count > 4096,
            "seconds": ProcessInfo.processInfo.systemUptime - start, "stages": stats, "editor_layer_seconds": times,
            "editor_layer_components": components,
            "memory_samples": memory]
        return try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    }
}

@main struct TiledBenchmark {
    static func pcm(_ path: String) throws -> [Float] {
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        guard file.processingFormat.channelCount == 1, file.processingFormat.sampleRate == 16000,
              file.length > 0, file.length <= Int64(UInt32.max),
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw GraniteError.invalidBundle("requires mono 16 kHz audio")
        }
        try file.read(into: buffer)
        return Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
    }
    static func main() async {
        setbuf(stdout, nil)
        do { try await run() }
        catch { FileHandle.standardError.write(Data((error.localizedDescription + "\n").utf8)); exit(1) }
    }
    static func run() async throws {
        let args = CommandLine.arguments
        if args.contains("--self-test") { AttentionMerger.selfTest(); return }
        func option(_ name: String) -> String? {
            guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
            return args[index + 1]
        }
        guard let model = option("--model"), let audioPath = option("--audio"), let destination = option("--output") else {
            print("--model BUNDLE --audio WAV --output JSON [--warmup-audio WAV --warmup-reference JSON] [--runs N]")
            return
        }
        let audio = try pcm(audioPath)
        if let delay = option("--trace-delay"), let seconds = Double(delay), seconds > 0 {
            print("Trace attachment delay", seconds, "pid", getpid())
            try await Task.sleep(for: .seconds(seconds))
        }
        let peak = Mutex<UInt64>(processFootprint())
        let sampler = Task.detached {
            while !Task.isCancelled {
                let value = processFootprint()
                peak.withLock { $0 = max($0, value) }
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        defer { sampler.cancel() }
        let start = ProcessInfo.processInfo.systemUptime
        let runtime = try TiledRuntime(root: URL(fileURLWithPath: model))
        try await runtime.prepare()
        let load = ProcessInfo.processInfo.systemUptime - start
        let loadPeak = peak.withLock { $0 }
        peak.withLock { $0 = processFootprint() }
        print("Load seconds", load)
        if let warmup = option("--warmup-audio") {
            let data = try await runtime.transcribe(pcm(warmup))
            let record = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            try data.write(to: URL(fileURLWithPath: destination + ".warmup.json"))
            print("Warmup transcript", record["text"]!)
            if let reference = option("--warmup-reference") {
                let expected = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: reference))) as! [String: Any]
                guard record["text"] as? String == expected["text"] as? String else {
                    throw GraniteError.stageFailed("warmup", "reference transcript mismatch")
                }
                print("Warmup validation passed")
            } else {
                print("Warmup completed without an exact-reference check")
            }
        }
        let warmupPeak = peak.withLock { $0 }
        peak.withLock { $0 = processFootprint() }
        var records: [[String: Any]] = []
        let thermal = ProcessInfo.processInfo.thermalState.rawValue
        for index in 0..<(Int(option("--runs") ?? "1") ?? 1) {
            let record: [String: Any]
            if let path = option("--segments") {
                let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
                let segments = manifest["segments"] as! [[String: Any]]
                var previous = 0
                var results: [[String: Any]] = []
                let start = ProcessInfo.processInfo.systemUptime
                for segment in segments {
                    let lower = segment["start_sample"] as! Int, upper = segment["end_sample"] as! Int
                    guard lower == previous, upper > lower, upper <= audio.count else { throw GraniteError.invalidBundle("segment coverage") }
                    let data = try await runtime.transcribe(Array(audio[lower..<upper]))
                    var result = try JSONSerialization.jsonObject(with: data) as! [String: Any]
                    result["start_sample"] = lower; result["end_sample"] = upper
                    results.append(result)
                    previous = upper
                    print("Segment", results.count, result["text"]!)
                }
                guard previous == audio.count else { throw GraniteError.invalidBundle("segments do not cover complete audio") }
                record = ["seconds": ProcessInfo.processInfo.systemUptime - start, "segments": results,
                    "segmentation_manifest": path, "experimental_segmentation": true,
                    "text": results.map { ($0["text"] as! String).trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator: " "),
                    "draft": results.map { ($0["draft"] as! String).trimmingCharacters(in: .whitespacesAndNewlines) }.joined(separator: " ")]
            } else {
                let data = try await runtime.transcribe(audio,
                    inputOutput: option("--input-output").map { URL(fileURLWithPath: $0) }, inputOnly: args.contains("--input-only"),
                    allowContextExtrapolation: args.contains("--allow-context-extrapolation"))
                record = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            }
            records.append(record)
            let report: [String: Any] = ["runtime": "Core AI tiled, ANE preference, native Swift", "audio": audioPath,
                "audio_seconds": Double(audio.count) / 16000, "model": model, "load_seconds": load,
                "load_peak_footprint_bytes": loadPeak, "warmup_peak_footprint_bytes": warmupPeak,
                "inference_peak_footprint_bytes": peak.withLock { $0 },
                "memory_scope": "Client phys_footprint sampled every 20 ms; excludes external driver allocations",
                "cache_rebuilds": await runtime.cacheRebuilds, "runs": records,
                "thermal_start": thermal, "thermal_end": ProcessInfo.processInfo.thermalState.rawValue,
                "os": ProcessInfo.processInfo.operatingSystemVersionString]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
                .write(to: URL(fileURLWithPath: destination), options: .atomic)
            print("Completed", index + 1, record["seconds"]!, record["text"]!)
        }
    }
}
