import CoreAI
import Foundation
import os

/// Executes one bounded audio chunk using reusable fixed-size tiles. Encoder
/// halos and full-key attention preserve the complete context within the chunk.
public actor GraniteTiledTranscriber: GraniteTranscribing {
    public let bundle: GraniteModelBundle
    public let computePolicy: GraniteComputePolicy
    private let encoderWidth: Int
    private let halo: Int
    private let projectorWidth: Int
    private let queryWidth: Int
    private let keyWidth: Int
    private let splitEditorAssets: Bool
    private let decoder: GraniteTokenDecoder
    private let embeddings: Data
    private var functions: [String: InferenceFunction] = [:]
    private var prepared = false
    private var busy = false
    private let signposter = OSSignposter(subsystem: "Lexeme.GraniteCoreAI", category: "Tiled")
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public var maximumChunkSeconds: Double { bundle.maximumChunkSeconds }

    public init(bundle: GraniteModelBundle, computePolicy: GraniteComputePolicy = .ane) throws {
        guard let tiles = bundle.tiles else { throw GraniteError.invalidBundle("expected tiled-v1") }
        self.bundle = bundle
        self.computePolicy = computePolicy
        encoderWidth = tiles.encoder; halo = tiles.halo; projectorWidth = tiles.projector
        queryWidth = tiles.query; keyWidth = tiles.key; splitEditorAssets = tiles.splitEditorAssets
        decoder = try GraniteTokenDecoder(data: Data(contentsOf: bundle.directory.appendingPathComponent("tokenizer.json")))
        embeddings = try Data(contentsOf: bundle.directory.appendingPathComponent("embeddings.f16"), options: .mappedIfSafe)
    }

    public func prepare() async throws {
        guard !busy else { throw GraniteError.invalidBundle("a transcription is already running") }
        busy = true
        defer { busy = false }
        try await load()
    }

    public func unload() {
        functions.removeAll()
        prepared = false
    }

    private func load() async throws {
        guard !prepared else { return }
        var stage = ""
        do {
            let stages = bundle.modelNames.map { ($0, false) } + (computePolicy == .hybrid ? (0..<16).map { ("encoder_\($0)", true) } : [])
            for (name, gpu) in stages {
                let options = SpecializationOptions(preferredComputeUnitKind: gpu ? .gpu : .neuralEngine)
                let prefix = gpu ? "gpu/" : ""
                stage = name
                try Task.checkCancellation()
                let url = bundle.directory.appendingPathComponent(name + ".aimodel").resolvingSymlinksInPath()
                let entries = !splitEditorAssets && name.hasPrefix("editor_") && name != "editor_head"
                    ? ["project", "finish"] : ["main"]
                func loadFunctions() async throws -> [String: InferenceFunction] {
                    let model = try await AIModel(contentsOf: url, options: options)
                    var loaded: [String: InferenceFunction] = [:]
                    for entry in entries {
                        guard let function = try model.loadFunction(named: entry) else { throw GraniteError.missingOutput(name + "/" + entry) }
                        loaded[prefix + name + "/" + entry] = function
                    }
                    return loaded
                }
                let loaded: [String: InferenceFunction]
                do { loaded = try await loadFunctions() }
                catch let error as GraniteError { throw error }
                catch {
                    try Task.checkCancellation()
                    // Function loading can detect a purged ANE specialization
                    // even when the containing AIModel loaded successfully.
                    try AIModelCache.default.deleteEntry(for: url, options: options)
                    loaded = try await loadFunctions()
                }
                functions.merge(loaded) { _, next in next }
            }
            prepared = true
        } catch {
            unload()
            if error is CancellationError { throw error }
            throw GraniteError.stageFailed("preparation of \(stage)", error.localizedDescription)
        }
    }

    private func run(_ name: String, _ inputs: [String: NDArray], entry: String = "main", gpu: Bool = false) async throws -> [String: GraniteTileTensor] {
        try Task.checkCancellation()
        let interval = signposter.beginInterval("Granite tile", id: signposter.makeSignpostID(), "\(gpu ? "gpu/" : "", privacy: .public)\(name, privacy: .public)/\(entry, privacy: .public)")
        defer { signposter.endInterval("Granite tile", interval) }
        let key = splitEditorAssets && name.hasPrefix("editor_") && name != "editor_head"
            ? name + "_" + entry + "/main" : name + "/" + entry
        guard let function = functions[(gpu ? "gpu/" : "") + key] else { throw GraniteError.missingOutput(key) }
        var result: InferenceFunction.Outputs
        do { result = try await function.run(inputs: inputs) }
        catch { throw GraniteError.stageFailed(key, error.localizedDescription) }
        try Task.checkCancellation()
        var outputs: [String: GraniteTileTensor] = [:]
        for name in function.descriptor.outputNames {
            guard let value = result.remove(name)?.ndArray else { throw GraniteError.missingOutput(name) }
            outputs[name] = GraniteTileTensor(value)
        }
        return outputs
    }

    public func transcribe(pcm: [Float]) async throws -> GraniteTranscript {
        guard !busy else { throw GraniteError.invalidBundle("a transcription is already running") }
        busy = true
        defer { busy = false }
        try Task.checkCancellation()
        guard pcm.count <= Int(maximumAudioSeconds * 16_000) else { throw GraniteError.inputTooLong }
        guard pcm.count >= 320 else { return GraniteTranscript(text: "", audioSeconds: Double(pcm.count) / 16_000) }
        try await load()
        var (multi, pooled, _) = try await encode(pcm)
        let ctc = try await head("ctc_head", pooled)
        pooled = GraniteTileTensor(0, 0)
        var audio = try await project(multi)
        multi = GraniteTileTensor(0, 0)
        let audioCount = audio.count
        let slots = GraniteCTC.editSlots(ctc, blank: bundle.blank, minimum: bundle.minimumEditLength)
        guard audioCount + slots.count <= bundle.editorPositions else { throw GraniteError.inputTooLong }
        var input = GraniteTileTensor(2048, audioCount + slots.count)
        input.copy(audio, to: 0, count: audioCount)
        audio = GraniteTileTensor(0, 0)
        embeddings.withUnsafeBytes { raw in
            let table = raw.bindMemory(to: Float16.self)
            for c in 0..<2048 { for (t, token) in slots.enumerated() {
                input.values[c * input.count + audioCount + t] = table[token * 2048 + c] * 12
            } }
        }
        let (output, _, _) = try await edit(input)
        let tokens = try await head("editor_head", output.tile(audioCount, slots.count))
        return GraniteTranscript(text: try decoder.decode(tokens), draft: try decoder.decode(ctc), tokenIDs: tokens,
                                 audioSeconds: Double(pcm.count) / 16_000)
    }

    func head(_ name: String, _ hidden: GraniteTileTensor) async throws -> [Int] {
        var ids: [Int] = []
        for left in stride(from: 0, to: hidden.count, by: 32) {
            let result = try await run(name, ["hidden": hidden.arrayTile(left, 32)])
            let winners = try GraniteCTC.winners(scores: result["scores"]!.values, indices: result["indices"]!.values,
                positions: 32, partitionSize: 2048, vocabularySize: 100352)
            ids.append(contentsOf: winners.prefix(min(32, hidden.count - left)))
        }
        return GraniteCTC.collapse(ids, blank: 100257)
    }

    func encode(_ pcm: [Float]) async throws -> (GraniteTileTensor, GraniteTileTensor, [String: Double]) {
        var phase = ProcessInfo.processInfo.systemUptime
        let mel = try GraniteFeatures().extract(pcm)
        let frames = mel.count / 160
        guard frames > 0 else { throw GraniteError.invalidBundle("empty audio") }
        var hidden = GraniteTileTensor(160, frames)
        for c in 0..<160 { for t in 0..<frames { hidden.values[c * frames + t] = Float16(mel[t * 160 + c]) } }
        var stats = ["features": ProcessInfo.processInfo.systemUptime - phase]
        phase = ProcessInfo.processInfo.systemUptime
        let interior = encoderWidth - 2 * halo
        var importance = GraniteTileTensor(1, frames)
        var multi = GraniteTileTensor(4096, frames)
        var pooled = GraniteTileTensor(1024, (frames + 3) / 4)
        for layer in 0..<16 {
            var next = GraniteTileTensor(1024, frames)
            let starts = Array(stride(from: 0, to: frames, by: interior))
            let gpuStarts = computePolicy == .hybrid && starts.count >= 2
                ? starts.enumerated().filter { $0.offset % 4 == 0 }.map(\.element) : []
            let aneStarts = starts.filter { !gpuStarts.contains($0) }
            // Each device has one sequential queue. Actor reentrancy at run()
            // allows both devices to work, without unbounded in-flight tiles.
            let layerHidden = hidden, layerImportance = importance
            async let gpuResults = encodeTiles(layer: layer, hidden: layerHidden, importance: layerImportance, starts: gpuStarts, gpu: true)
            let aneResults = try await encodeTiles(layer: layer, hidden: hidden, importance: importance, starts: aneStarts, gpu: false)
            let results = try await gpuResults + aneResults
            for (left, outputs) in results {
                let count = min(interior, frames - left)
                next.copy(outputs["output"]!, from: halo, to: left, count: count)
                if layer == 7 { importance.copy(outputs["aux"]!, from: halo, to: left, count: count) }
                if layer == 15 { pooled.copy(outputs["aux"]!, from: halo / 4, to: left / 4, count: (count + 3) / 4) }
            }
            hidden = next
            if layer % 4 == 3 { multi.copy(hidden, to: 0, count: frames, channelOffset: (layer / 4) * 1024) }
        }
        stats["encoder"] = ProcessInfo.processInfo.systemUptime - phase
        return (multi, pooled, stats)
    }

    private func encodeTiles(layer: Int, hidden: GraniteTileTensor, importance: GraniteTileTensor,
                             starts: [Int], gpu: Bool) async throws -> [(Int, [String: GraniteTileTensor])] {
        var results: [(Int, [String: GraniteTileTensor])] = []
        for left in starts {
            var valid = GraniteTileTensor(1, encoderWidth)
            var mask = GraniteTileTensor(encoderWidth, 200)
            for i in 0..<encoderWidth {
                valid.values[i] = (0..<hidden.count).contains(left - halo + i) ? 1 : 0
                if valid.values[i] == 0 { for j in 0..<200 { mask.values[i * 200 + j] = -40000 } }
            }
            let outputs = try await run("encoder_\(layer)", ["hidden": hidden.arrayTile(left - halo, encoderWidth),
                "mask": mask.array(shape: [encoderWidth / 200, 200, 1, 200]), "valid": valid.array(),
                "importance": importance.arrayTile(left - halo, encoderWidth)], gpu: gpu)
            results.append((left, outputs))
        }
        return results
    }

    func project(_ multi: GraniteTileTensor) async throws -> GraniteTileTensor {
        let frames = multi.count
        var audio = GraniteTileTensor(2048, frames / 5)
        for left in stride(from: 0, to: frames, by: projectorWidth) {
            var valid = GraniteTileTensor(1, projectorWidth)
            for i in 0..<projectorWidth where left + i < frames { valid.values[i] = 1 }
            let outputs = try await run("projector", ["multi": multi.arrayTile(left, projectorWidth), "valid": valid.array()])
            let count = min(projectorWidth / 5, audio.count - left / 5)
            audio.copy(outputs["output"]!, to: left / 5, count: count)
        }
        return audio
    }

    func edit(_ initial: GraniteTileTensor) async throws -> (GraniteTileTensor, [Double], [[String: Double]]) {
        let length = initial.count
        var hidden = initial
        var cosine = GraniteTileTensor(128, length), sine = GraniteTileTensor(128, length)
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
            var query = GraniteTileTensor(2048, length), key = GraniteTileTensor(512, length), value = GraniteTileTensor(512, length)
            for left in stride(from: 0, to: length, by: queryWidth) {
                let outputs = try await run("editor_\(layer)", ["hidden": hidden.arrayTile(left, queryWidth),
                    "cos": cosine.arrayTile(left, queryWidth), "sin": sine.arrayTile(left, queryWidth)], entry: "project")
                let count = min(queryWidth, length - left)
                query.copy(outputs["query"]!, to: left, count: count)
                key.copy(outputs["key"]!, to: left, count: count)
                value.copy(outputs["value"]!, to: left, count: count)
            }
            let projectSeconds = ProcessInfo.processInfo.systemUptime - start
            var keys: [[String: NDArray]] = []
            for left in stride(from: 0, to: length, by: keyWidth) {
                var mask = GraniteTileTensor(keyWidth, 1)
                for i in min(keyWidth, length - left)..<keyWidth { mask.values[i] = -40000 }
                keys.append(["key": key.arrayTile(left, keyWidth), "value": value.arrayTile(left, keyWidth), "mask": mask.array()])
            }
            var next = GraniteTileTensor(2048, length)
            for left in stride(from: 0, to: length, by: queryWidth) {
                let queryArray = query.arrayTile(left, queryWidth)
                var merger = GraniteAttentionMerger(width: queryWidth)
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
                let attended = GraniteTileTensor(GraniteFloatPacking.demote(merger.mean), 2048, queryWidth)
                let outputs = try await run("editor_\(layer)", ["hidden": hidden.arrayTile(left, queryWidth),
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
        }
        return (hidden, times, components)
    }

}
