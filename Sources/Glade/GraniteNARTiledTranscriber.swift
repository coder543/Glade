import Foundation
import os

#if canImport(CoreAI)
  import CoreAI
#endif

/// Stage ownership used by the recording scheduler and explicit benchmarks.
enum GraniteNARExecutionStage: String, Sendable {
  case all, acoustic, editor
  func includes(_ name: String) -> Bool {
    let acoustic = name.hasPrefix("encoder_") || name == "ctc_head" || name == "projector"
    return self == .all || (self == .acoustic ? acoustic : !acoustic)
  }
}

struct GraniteNAREncodedChunk: Sendable {
  let audio: STTTileTensor
  let draft: [Int]
  let sampleCount: Int
}

extension STTTranscribing {
  /// Whether this runtime uses staged two-pass recording inference
  /// (acoustic encode pass, then editor pass, weights released
  /// between). Clients that retain runtimes across segments must
  /// not force such runtimes into single-pass inference.
  public var usesStagedRecordingInference: Bool {
    get async {
      await (self as? any GraniteNARStagedTranscribing)?.supportsStagedTranscription ?? false
    }
  }
}

protocol GraniteNARStagedTranscribing: STTTranscribing {
  var supportsStagedTranscription: Bool { get }
  func prepare(stage: GraniteNARExecutionStage) async throws
  func encodeChunk(pcm: STTMono16kPCM) async throws -> GraniteNAREncodedChunk
  func editChunk(_ chunk: GraniteNAREncodedChunk) async throws -> STTTranscript
}

/// Executes one bounded audio chunk using reusable fixed-size tiles. Encoder
/// halos and full-key attention preserve the complete context within the chunk.
#if canImport(CoreAI)
  public actor GraniteNARTiledTranscriber: GraniteNARStagedTranscribing {
    public nonisolated let bundle: GraniteNARModelBundle
    public let computePolicy: GraniteNARComputePolicy
    private let encoderWidth: Int
    private let halo: Int
    private let projectorWidth: Int
    private let queryWidth: Int
    private let keyWidth: Int
    private let splitEditorAssets: Bool
    private let fusedEditor: Bool
    private let fusedEditorOnly: Bool
    private let useComputeStream: Bool
    private let maximumEnqueuedEditorLayers: Int
    private let maximumEnqueuedEncoderLayers: Int
    /// Direct/interleaved inference policy. Recording-wide stages default to
    /// all shapes on both platforms; an explicit override applies to both paths.
    public nonisolated let retainAllShapes: Bool
    private let shapeResidencyOverride: Bool?
    nonisolated let supportsStagedTranscription: Bool
    private var stageRetainsAllShapes: Bool {
      shapeResidencyOverride ?? (loadedStage != .all || retainAllShapes)
    }
    private let preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)?
    private let decoder: STTTokenDecoder
    private var embeddings: Data?
    private var loadedStage: GraniteNARExecutionStage = .all
    private var functions: [String: InferenceFunction] = [:]
    private var prepared = false
    private var fallbackPrepared = false
    private var fusedPrepared = false
    private var busy = false
    // Bounded diagnostic counters for explicit model benchmarks.
    var editorShapeCounts: [Int: Int] = [:]
    var encoderShapeCounts: [Int: Int] = [:]
    private var benchmarkUsesMaximumEncoderShape = false
    private var benchmarkEvent: (@Sendable (String) -> Void)?
    func setBenchmarkObserver(_ observer: (@Sendable (String) -> Void)?) throws {
      guard !busy else { throw STTError.busy }
      benchmarkEvent = observer
    }
    func setBenchmarkMaximumEncoderShape(_ enabled: Bool) throws {
      guard !busy else { throw STTError.busy }
      benchmarkUsesMaximumEncoderShape = enabled
    }
    func resetShapeCounts() {
      editorShapeCounts.removeAll(keepingCapacity: true)
      encoderShapeCounts.removeAll(keepingCapacity: true)
    }
    private let signposter = OSSignposter(subsystem: "Glade", category: "GraniteNAR")
    public nonisolated var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public nonisolated var maximumChunkSeconds: Double { bundle.maximumChunkSeconds }

    public init(
      bundle: GraniteNARModelBundle, computePolicy: GraniteNARComputePolicy = .ane,
      useComputeStream: Bool = true,
      maximumEnqueuedEditorLayers: Int = 40, maximumEnqueuedEncoderLayers: Int = 16,
      retainAllShapes: Bool? = nil,
      preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)? = nil
    ) throws {
      guard let tiles = bundle.tiles else { throw STTError.unsupportedConfiguration("expected tiled-v1") }
      let supportsSelectedShapes = tiles.halo == 0 && tiles.fusedEditorOnly && computePolicy == .ane
      self.shapeResidencyOverride = retainAllShapes
      self.supportsStagedTranscription = supportsSelectedShapes && useComputeStream
      #if os(iOS)
        let retainAllShapes = retainAllShapes ?? !supportsSelectedShapes
      #else
        let retainAllShapes = retainAllShapes ?? true
      #endif
      guard tiles.halo != 0 || computePolicy == .ane else {
        throw STTError.unsupportedConfiguration(
          "whole-chunk encoder bundles currently support ANE scheduling only")
      }
      guard (1...40).contains(maximumEnqueuedEditorLayers) else {
        throw STTError.invalidInput("editor queue must contain 1...40 layers")
      }
      guard (1...16).contains(maximumEnqueuedEncoderLayers) else {
        throw STTError.invalidInput("encoder queue must contain 1...16 layers")
      }
      guard !tiles.fusedEditorOnly || useComputeStream else {
        throw STTError.unsupportedConfiguration("fused-only editor requires compute stream execution")
      }
      guard retainAllShapes || supportsSelectedShapes else {
        throw STTError.unsupportedConfiguration(
          "selected-shape residency requires a whole-chunk ANE bundle with fused editor")
      }
      self.bundle = bundle
      self.computePolicy = computePolicy
      self.useComputeStream = useComputeStream
      self.maximumEnqueuedEditorLayers = maximumEnqueuedEditorLayers
      self.maximumEnqueuedEncoderLayers = maximumEnqueuedEncoderLayers
      self.retainAllShapes = retainAllShapes
      self.preparationProgress = preparationProgress
      encoderWidth = tiles.encoder
      halo = tiles.halo
      projectorWidth = tiles.projector
      queryWidth = tiles.query
      keyWidth = tiles.key
      splitEditorAssets = tiles.splitEditorAssets
      fusedEditor = tiles.fusedEditor
      fusedEditorOnly = tiles.fusedEditorOnly
      decoder = try STTTokenDecoder(
        data: Data(contentsOf: bundle.directory.appendingPathComponent("tokenizer.json")))
    }

    public func prepare() async throws {
      try await prepare(stage: .all)
    }

    func prepare(stage: GraniteNARExecutionStage) async throws {
      guard !busy else { throw STTError.busy }
      guard stage == .all || (halo == 0 && fusedEditorOnly && computePolicy == .ane) else {
        throw STTError.unsupportedConfiguration(
          "staged preparation requires whole-chunk ANE and fused editor assets")
      }
      busy = true
      defer { busy = false }
      if stage != loadedStage {
        try await unload()
        loadedStage = stage
      }
      try await load()
    }

    public func unload() async {
      benchmarkEvent?("unload.begin")
      functions.removeAll()
      embeddings = nil
      loadedStage = .all
      prepared = false
      fallbackPrepared = false
      fusedPrepared = false
      benchmarkEvent?("unload.end")
    }

    private func load(includeFallback: Bool = false) async throws {
      guard !includeFallback || !fusedEditorOnly else {
        throw STTError.unsupportedConfiguration("fused-only bundle has no tiled editor fallback")
      }
      let separateFused = fusedEditor && splitEditorAssets
      let wantFused = separateFused && useComputeStream && !includeFallback
      guard
        !prepared || (includeFallback && !fallbackPrepared)
          || (wantFused && !fusedPrepared)
      else { return }
      var stage = ""
      do {
        if loadedStage != .acoustic && embeddings == nil {
          embeddings = try Data(
            contentsOf: bundle.directory.appendingPathComponent("embeddings.f16"),
            options: .mappedIfSafe)
        }
        if separateFused {
          // No editor work is in flight at a path transition. Releasing
          // unused functions avoids exhausting ANE program resources.
          functions = functions.filter { key, _ in
            let name = key.split(separator: "/").dropLast().last.map(String.init) ?? ""
            let fallback =
              name == "attention" || name.hasSuffix("_project") || name.hasSuffix("_finish")
            let fused = name.hasPrefix("editor_") && name != "editor_head" && !fallback
            return wantFused ? !fallback : !fused
          }
        }
        let candidates =
          bundle.modelNames.map { ($0, false) }
          + (computePolicy != .ane ? (0..<16).map { ("encoder_\($0)", true) } : [])
          + (computePolicy == .hybridAttention && !fusedEditorOnly ? [("attention", true)] : [])
        let stages = candidates.filter { name, _ in
          guard loadedStage.includes(name) else { return false }
          guard separateFused else { return true }
          let fallback =
            name == "attention" || name.hasSuffix("_project") || name.hasSuffix("_finish")
          let fused = name.hasPrefix("editor_") && name != "editor_head" && !fallback
          return !((wantFused && fallback) || (!wantFused && fused))
        }
        var completed = 0
        for (name, gpu) in stages {
          // The experimental separate assets duplicate weights. Avoid
          // retaining both sets of ANE programs for the common path.
          let isFallback =
            name == "attention" || name.hasSuffix("_project") || name.hasSuffix("_finish")
          let isFused = name.hasPrefix("editor_") && name != "editor_head" && !isFallback
          let options = SpecializationOptions(preferredComputeUnitKind: gpu ? .gpu : .neuralEngine)
          let prefix = gpu ? "gpu/" : ""
          stage = name
          try Task.checkCancellation()
          let url = bundle.directory.appendingPathComponent(name + ".aimodel")
            .resolvingSymlinksInPath()
          let entries: [String]
          if bundle.specializedEncoderTiles && name.hasPrefix("encoder_") {
            let buckets = bundle.tiles!.encoderBuckets
            entries = (stageRetainsAllShapes ? buckets : Array(buckets.prefix(1))).map {
              bundle.entrypoint(for: name, capacity: $0)
            }
          } else if bundle.specializedEditor && isFused {
            let buckets = bundle.editorPositionBuckets
            entries = (stageRetainsAllShapes ? buckets : Array(buckets.prefix(1))).map {
              bundle.entrypoint(for: name, capacity: $0)
            }
          } else {
            entries =
              !fusedEditorOnly && !splitEditorAssets && name.hasPrefix("editor_")
                && name != "editor_head"
              ? (fusedEditor ? ["main", "project", "finish"] : ["project", "finish"]) : ["main"]
          }
          await preparationProgress?(
            .init(
              asset: prefix + name, completedAssets: completed, totalAssets: stages.count,
              functionCount: entries.count, phase: .starting, seconds: 0))
          let begin = ProcessInfo.processInfo.systemUptime
          if entries.allSatisfy({ functions[prefix + name + "/" + $0] != nil }) {
            completed += 1
            await preparationProgress?(
              .init(
                asset: prefix + name, completedAssets: completed, totalAssets: stages.count,
                functionCount: entries.count, phase: .ready, seconds: 0))
            continue
          }
          // Function loading can detect a purged ANE specialization
          // even when the containing AIModel loaded successfully; the
          // shared loader retries once through the cache API.
          let benchmarkEvent = self.benchmarkEvent
          let preparationProgress = self.preparationProgress
          let completedAtStart = completed
          let loaded = try await CoreAIModelAsset.loadFunctions(
            asset: url, options: options,
            onRetry: { detail in
              await preparationProgress?(
                .init(
                  asset: prefix + name, completedAssets: completedAtStart, totalAssets: stages.count,
                  functionCount: entries.count, phase: .retrying,
                  seconds: ProcessInfo.processInfo.systemUptime - begin,
                  detail: detail))
            },
            load: { model in
              benchmarkEvent?("prepare.\(name).model.begin")
              var loaded: [String: InferenceFunction] = [:]
              for entry in entries {
                guard let function = try model.loadFunction(named: entry) else {
                  throw STTError.missingOutput(name + "/" + entry)
                }
                loaded[prefix + name + "/" + entry] = function
                benchmarkEvent?("prepare.\(name).\(entry).loaded")
              }
              benchmarkEvent?("prepare.\(name).model.end")
              return loaded
            })
          functions.merge(loaded) { _, next in next }
          completed += 1
          let seconds = ProcessInfo.processInfo.systemUptime - begin
          await preparationProgress?(
            .init(
              asset: prefix + name, completedAssets: completed, totalAssets: stages.count,
              functionCount: entries.count, phase: .ready, seconds: seconds))
        }
        prepared = true
        fallbackPrepared =
          includeFallback || !fusedEditor || !splitEditorAssets || !useComputeStream
        fusedPrepared = wantFused
      } catch {
        try await unload()
        if error is CancellationError { throw error }
        throw STTError.stageFailed("preparation of \(stage)", error.localizedDescription)
      }
    }

    /// Called at a completed network boundary, before enqueuing its next pass.
    /// Shape changes release old handles; all model positions and weights remain
    /// unchanged. AIModel reuses the same public specialization cache.
    private func selectShape(names: [String], capacity: Int) async throws {
      guard !stageRetainsAllShapes else { return }
      let pending = names.filter {
        functions[$0 + "/" + bundle.entrypoint(for: $0, capacity: capacity)] == nil
      }
      guard !pending.isEmpty else { return }
      benchmarkEvent?("shape.\(names[0]).\(capacity).begin")
      defer { benchmarkEvent?("shape.\(names[0]).\(capacity).end") }
      let interval = signposter.beginInterval(
        "GraniteNAR shape loading", id: signposter.makeSignpostID(),
        "\(pending[0], privacy: .public) capacity=\(capacity) assets=\(pending.count)")
      defer { signposter.endInterval("GraniteNAR shape loading", interval) }
      for name in pending {
        try Task.checkCancellation()
        let entry = bundle.entrypoint(for: name, capacity: capacity)
        let key = name + "/" + entry
        if functions[key] != nil { continue }
        functions = functions.filter { !$0.key.hasPrefix(name + "/") }
        let url = bundle.directory.appendingPathComponent(name + ".aimodel")
          .resolvingSymlinksInPath()
        let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        let begin = ProcessInfo.processInfo.systemUptime
        let loaded: [String: InferenceFunction]
        do {
          loaded = try await CoreAIModelAsset.loadFunctions(
            asset: url, options: options, names: [entry],
            onRetry: { detail in
              await preparationProgress?(
                .init(
                  asset: name, completedAssets: 0, totalAssets: pending.count,
                  functionCount: 1, phase: .retrying,
                  seconds: ProcessInfo.processInfo.systemUptime - begin,
                  detail: detail))
            })
        } catch let error as STTError {
          throw error
        } catch let error as CancellationError {
          throw error
        } catch {
          throw STTError.stageFailed("loading " + key, error.localizedDescription)
        }
        guard let function = loaded[entry] else {
          throw STTError.missingOutput(key)
        }
        functions[key] = function
      }
    }

    private func run(
      _ name: String, _ inputs: [String: NDArray], entry: String = "main", gpu: Bool = false
    ) async throws -> [String: STTTileTensor] {
      try Task.checkCancellation()
      let interval = signposter.beginInterval(
        "GraniteNAR tile", id: signposter.makeSignpostID(),
        "\(gpu ? "gpu/" : "", privacy: .public)\(name, privacy: .public)/\(entry, privacy: .public)"
      )
      defer { signposter.endInterval("GraniteNAR tile", interval) }
      let key =
        splitEditorAssets && name.hasPrefix("editor_") && name != "editor_head"
        ? name + "_" + entry + "/main" : name + "/" + entry
      guard let function = functions[(gpu ? "gpu/" : "") + key] else {
        throw STTError.missingOutput(key)
      }
      var result: InferenceFunction.Outputs
      do { result = try await function.run(inputs: inputs) } catch {
        throw STTError.stageFailed(key, error.localizedDescription)
      }
      try Task.checkCancellation()
      var outputs: [String: STTTileTensor] = [:]
      for name in function.descriptor.outputNames {
        guard let value = result.remove(name)?.ndArray else {
          throw STTError.missingOutput(name)
        }
        outputs[name] = STTTileTensor(value)
      }
      return outputs
    }

    public func transcribe(pcm pcm16k: STTMono16kPCM) async throws -> STTTranscript {
      let pcm = pcm16k.samples
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try Task.checkCancellation()
      guard pcm.count <= Int(maximumAudioSeconds * 16_000) else { throw STTError.inputTooLong }
      guard pcm.count >= 320 else {
        return STTTranscript(text: "", audioSeconds: Double(pcm.count) / 16_000)
      }
      if loadedStage != .all { try await unload() }
      if !prepared { try await load() }
      benchmarkEvent?("chunk.\(pcm.count).begin")
      defer { benchmarkEvent?("chunk.end") }
      let encoded = try await encodeForEditing(pcm)
      return try await finishEncoded(encoded)
    }

    /// Stage boundaries contain only completed CPU-owned FP16 values and IDs.
    /// No AsyncValue or inference-function handle escapes into the disk spool.
    func encodeChunk(pcm pcm16k: STTMono16kPCM) async throws -> GraniteNAREncodedChunk {
      let pcm = pcm16k.samples
      guard !busy, prepared, loadedStage == .acoustic else {
        throw STTError.invalidState("acoustic stage must be prepared and idle")
      }
      guard pcm.count <= Int(maximumAudioSeconds * 16_000) else { throw STTError.inputTooLong }
      busy = true
      defer { busy = false }
      try Task.checkCancellation()
      if pcm.count < 320 {
        return GraniteNAREncodedChunk(
          audio: STTTileTensor(2048, 0), draft: [], sampleCount: pcm.count)
      }
      return try await encodeForEditing(pcm)
    }

    func editChunk(_ chunk: GraniteNAREncodedChunk) async throws -> STTTranscript {
      guard !busy, prepared, loadedStage == .editor else {
        throw STTError.invalidState("editor stage must be prepared and idle")
      }
      busy = true
      defer { busy = false }
      try Task.checkCancellation()
      if chunk.sampleCount < 320 {
        return STTTranscript(text: "", audioSeconds: Double(chunk.sampleCount) / 16000)
      }
      return try await finishEncoded(chunk)
    }

    private func encodeForEditing(_ pcm: [Float]) async throws -> GraniteNAREncodedChunk {
      var (multi, pooled, _) = try await encode(pcm)
      benchmarkEvent?("encoder.end")
      let ctc = try await head("ctc_head", pooled)
      benchmarkEvent?("ctc.end")
      pooled = STTTileTensor(0, 0)
      let audioCount = multi.count / 5
      let slots = STTCTC.editSlots(ctc, blank: bundle.blank, minimum: bundle.minimumEditLength)
      guard audioCount + slots.count <= bundle.editorPositions else {
        throw STTError.editorCapacityExceeded(
          required: audioCount + slots.count, capacity: bundle.editorPositions)
      }
      let audio = try await project(multi)
      benchmarkEvent?("projector.end")
      return GraniteNAREncodedChunk(audio: audio, draft: ctc, sampleCount: pcm.count)
    }

    private func finishEncoded(_ chunk: GraniteNAREncodedChunk) async throws -> STTTranscript {
      let audioCount = chunk.audio.count
      let slots = STTCTC.editSlots(
        chunk.draft, blank: bundle.blank, minimum: bundle.minimumEditLength)
      guard audioCount + slots.count <= bundle.editorPositions else {
        throw STTError.editorCapacityExceeded(
          required: audioCount + slots.count, capacity: bundle.editorPositions)
      }
      guard let embeddings else {
        throw STTError.invalidState("input embeddings are not loaded")
      }
      var input = STTTileTensor(2048, audioCount + slots.count)
      input.copy(chunk.audio, to: 0, count: audioCount)
      embeddings.withUnsafeBytes { raw in
        let table = raw.bindMemory(to: Float16.self)
        for c in 0..<2048 {
          for (t, token) in slots.enumerated() {
            input.values[c * input.count + audioCount + t] = table[token * 2048 + c] * 12
          }
        }
      }
      let (output, _, _) = try await edit(input)
      benchmarkEvent?("editor.end")
      let tokens = try await head("editor_head", output.tile(audioCount, slots.count))
      benchmarkEvent?("head.end")
      return STTTranscript(
        text: try decoder.decode(tokens), draft: try decoder.decode(chunk.draft), tokenIDs: tokens,
        audioSeconds: Double(chunk.sampleCount) / 16_000)
    }

    private func requiredOutput(
      _ outputs: [String: STTTileTensor], _ key: String
    ) throws -> STTTileTensor {
      guard let value = outputs[key] else { throw STTError.missingOutput(key) }
      return value
    }

    func head(_ name: String, _ hidden: STTTileTensor) async throws -> [Int] {
      var ids: [Int] = []
      for left in stride(from: 0, to: hidden.count, by: 32) {
        let result = try await run(name, ["hidden": hidden.arrayTile(left, 32)])
        let winners = try STTCTC.winners(
          scores: try requiredOutput(result, "scores").values,
          indices: try requiredOutput(result, "indices").values,
          positions: 32, partitionSize: 2048, vocabularySize: 100352)
        ids.append(contentsOf: winners.prefix(min(32, hidden.count - left)))
      }
      return STTCTC.collapse(ids, blank: 100257)
    }

    func encode(_ pcm: [Float]) async throws -> (
      STTTileTensor, STTTileTensor, [String: Double]
    ) {
      var phase = ProcessInfo.processInfo.systemUptime
      let mel = try STTFeatures().extract(STTMono16kPCM(trustedSamples: pcm))
      benchmarkEvent?("features.end")
      let frames = mel.count / 160
      guard frames > 0 else { throw STTError.invalidInput("empty audio") }
      var hidden = STTTileTensor(160, frames)
      for c in 0..<160 {
        for t in 0..<frames { hidden.values[c * frames + t] = Float16(mel[t * 160 + c]) }
      }
      var stats = ["features": ProcessInfo.processInfo.systemUptime - phase]
      phase = ProcessInfo.processInfo.systemUptime
      if halo == 0 {
        // A whole-chunk graph has no artificial tile boundary, so it needs
        // no halo. It must never be repeated on disjoint acoustic pieces.
        guard frames <= encoderWidth else { throw STTError.inputTooLong }
        let result = try await encodeWholeOnStream(hidden)
        stats["encoder"] = ProcessInfo.processInfo.systemUptime - phase
        return (result.0, result.1, stats)
      }
      let interior = encoderWidth - 2 * halo
      var importance = STTTileTensor(1, frames)
      var multi = STTTileTensor(4096, frames)
      var pooled = STTTileTensor(1024, (frames + 3) / 4)
      for layer in 0..<16 {
        var next = STTTileTensor(1024, frames)
        let starts = Array(stride(from: 0, to: frames, by: interior))
        let gpuStarts =
          computePolicy != .ane && starts.count >= 2
          ? starts.enumerated().filter { $0.offset % 4 == 0 }.map(\.element) : []
        let aneStarts = starts.filter { !gpuStarts.contains($0) }
        // Each device has one sequential queue. Actor reentrancy at run()
        // allows both devices to work, without unbounded in-flight tiles.
        let layerHidden = hidden
        let layerImportance = importance
        async let gpuResults = encodeTiles(
          layer: layer, hidden: layerHidden, importance: layerImportance, starts: gpuStarts,
          gpu: true)
        let aneResults = try await encodeTiles(
          layer: layer, hidden: hidden, importance: importance, starts: aneStarts, gpu: false)
        let results = try await gpuResults + aneResults
        for (left, outputs) in results {
          let count = min(interior, frames - left)
          next.copy(try requiredOutput(outputs, "output"), from: halo, to: left, count: count)
          if layer == 7 {
            importance.copy(
              try requiredOutput(outputs, "aux"), from: halo, to: left, count: count)
          }
          if layer == 15 {
            pooled.copy(
              try requiredOutput(outputs, "aux"), from: halo / 4, to: left / 4,
              count: (count + 3) / 4)
          }
        }
        hidden = next
        if layer % 4 == 3 {
          multi.copy(hidden, to: 0, count: frames, channelOffset: (layer / 4) * 1024)
        }
      }
      stats["encoder"] = ProcessInfo.processInfo.systemUptime - phase
      return (multi, pooled, stats)
    }

    private func encodeWholeOnStream(_ initial: STTTileTensor) async throws -> (
      STTTileTensor, STTTileTensor
    ) {
      let encoderWidth =
        try benchmarkUsesMaximumEncoderShape
        ? self.encoderWidth
        : GraniteNARModelBundle.capacity(for: initial.count, buckets: bundle.tiles!.encoderBuckets)
      try await selectShape(names: (0..<16).map { "encoder_\($0)" }, capacity: encoderWidth)
      encoderShapeCounts[encoderWidth, default: 0] += 1
      let interval = signposter.beginInterval(
        "GraniteNAR encoder stream", id: signposter.makeSignpostID())
      defer { signposter.endInterval("GraniteNAR encoder stream", interval) }
      let stream = ComputeStream()
      var valid = STTTileTensor(1, encoderWidth)
      var mask = STTTileTensor(encoderWidth, 200)
      for i in 0..<encoderWidth {
        valid.values[i] = i < initial.count ? 1 : 0
        if i >= initial.count { for j in 0..<200 { mask.values[i * 200 + j] = -40000 } }
      }
      let validValue = InferenceFunction.AsyncValue(valid.array())
      let maskValue = InferenceFunction.AsyncValue(
        mask.array(shape: [encoderWidth / 200, 200, 1, 200]))
      var hidden = InferenceFunction.AsyncValue(initial.arrayTile(0, encoderWidth))
      var importance = InferenceFunction.AsyncValue(STTTileTensor(1, encoderWidth).array())
      var captures: [InferenceFunction.AsyncValue] = []
      var lastOutputs: [String: InferenceFunction.AsyncValue] = [:]
      do {
        for layer in 0..<16 {
          try Task.checkCancellation()
          let name = "encoder_\(layer)"
          let key = name + "/" + bundle.entrypoint(for: name, capacity: encoderWidth)
          guard let function = functions[key] else { throw STTError.missingOutput(key) }
          lastOutputs = try function.encode(
            inputs: [
              "hidden": hidden, "valid": validValue,
              "mask": maskValue, "importance": importance,
            ], to: stream)
          guard let next = lastOutputs["output"] else { throw STTError.missingOutput(key) }
          hidden = next
          if layer == 7 {
            guard let aux = lastOutputs["aux"] else {
              throw STTError.missingOutput("encoder importance")
            }
            importance = aux
          }
          if layer % 4 == 3 { captures.append(hidden) }
          if (layer + 1) % maximumEnqueuedEncoderLayers == 0 && layer != 15 {
            // Await completion without making Swift element arrays.
            // Detach ready values from the completed producer chain,
            // retaining the hidden states required by the projector.
            guard let ready = try await hidden.ndArray else {
              throw STTError.missingOutput("encoder queue boundary")
            }
            hidden = InferenceFunction.AsyncValue(ready)
            for i in captures.indices {
              guard let array = try await captures[i].ndArray else {
                throw STTError.missingOutput("encoder capture boundary")
              }
              captures[i] = InferenceFunction.AsyncValue(array)
            }
            if layer >= 7 {
              guard let array = try await importance.ndArray else {
                throw STTError.missingOutput("encoder importance boundary")
              }
              importance = InferenceFunction.AsyncValue(array)
            }
            lastOutputs = ["output": hidden]
          }
        }
        guard let pooledArray = try await lastOutputs["aux"]?.ndArray else {
          throw STTError.missingOutput("encoder pooled")
        }
        let pooled = STTTileTensor(pooledArray).tile(0, (initial.count + 3) / 4)
        var multi = STTTileTensor(4096, initial.count)
        for (i, capture) in captures.enumerated() {
          guard let array = try await capture.ndArray else {
            throw STTError.missingOutput("encoder hidden state")
          }
          multi.copy(STTTileTensor(array), to: 0, count: initial.count, channelOffset: i * 1024)
        }
        guard pooled.values.allSatisfy(\.isFinite), multi.values.allSatisfy(\.isFinite) else {
          throw STTError.nonfiniteOutput
        }
        return (multi, pooled)
      } catch {
        for value in lastOutputs.values { _ = try? await value.ndArray }
        throw error
      }
    }

    private func encodeTiles(
      layer: Int, hidden: STTTileTensor, importance: STTTileTensor,
      starts: [Int], gpu: Bool
    ) async throws -> [(Int, [String: STTTileTensor])] {
      var results: [(Int, [String: STTTileTensor])] = []
      for left in starts {
        var valid = STTTileTensor(1, encoderWidth)
        var mask = STTTileTensor(encoderWidth, 200)
        for i in 0..<encoderWidth {
          valid.values[i] = (0..<hidden.count).contains(left - halo + i) ? 1 : 0
          if valid.values[i] == 0 { for j in 0..<200 { mask.values[i * 200 + j] = -40000 } }
        }
        let outputs = try await run(
          "encoder_\(layer)",
          [
            "hidden": hidden.arrayTile(left - halo, encoderWidth),
            "mask": mask.array(shape: [encoderWidth / 200, 200, 1, 200]), "valid": valid.array(),
            "importance": importance.arrayTile(left - halo, encoderWidth),
          ], gpu: gpu)
        results.append((left, outputs))
      }
      return results
    }

    func project(_ multi: STTTileTensor) async throws -> STTTileTensor {
      let frames = multi.count
      var audio = STTTileTensor(2048, frames / 5)
      for left in stride(from: 0, to: frames, by: projectorWidth) {
        var valid = STTTileTensor(1, projectorWidth)
        for i in 0..<projectorWidth where left + i < frames { valid.values[i] = 1 }
        let outputs = try await run(
          "projector", ["multi": multi.arrayTile(left, projectorWidth), "valid": valid.array()])
        let count = min(projectorWidth / 5, audio.count - left / 5)
        audio.copy(try requiredOutput(outputs, "output"), to: left / 5, count: count)
      }
      return audio
    }

    func edit(_ initial: STTTileTensor) async throws -> (
      STTTileTensor, [Double], [[String: Double]]
    ) {
      let length = initial.count
      guard length <= bundle.editorPositions else {
        throw STTError.editorCapacityExceeded(
          required: length, capacity: bundle.editorPositions)
      }
      var hidden = initial
      var cosine = STTTileTensor(128, length)
      var sine = STTTileTensor(128, length)
      for c in 0..<128 {
        let frequency = pow(Float(10000), -Float(2 * (c % 64)) / 128)
        for t in 0..<length {
          cosine.values[c * length + t] = Float16(cos(Float(t) * frequency))
          sine.values[c * length + t] = Float16(sin(Float(t) * frequency))
        }
      }
      // A complete key tile needs no host softmax reduction. Keep the whole
      // editor chain as asynchronous runtime values, reading back only once.
      if useComputeStream && keyWidth == queryWidth && length <= queryWidth {
        try await load()
        return try await editOnStream(initial, cosine: cosine, sine: sine)
      }
      try await load(includeFallback: true)
      var times: [Double] = []
      var components: [[String: Double]] = []
      for layer in 0..<40 {
        let start = ProcessInfo.processInfo.systemUptime
        var attentionSeconds = 0.0
        var mergeSeconds = 0.0
        var finishSeconds = 0.0
        var query = STTTileTensor(2048, length)
        var key = STTTileTensor(512, length)
        var value = STTTileTensor(512, length)
        for left in stride(from: 0, to: length, by: queryWidth) {
          let outputs = try await run(
            "editor_\(layer)",
            [
              "hidden": hidden.arrayTile(left, queryWidth),
              "cos": cosine.arrayTile(left, queryWidth), "sin": sine.arrayTile(left, queryWidth),
            ], entry: "project")
          let count = min(queryWidth, length - left)
          query.copy(try requiredOutput(outputs, "query"), to: left, count: count)
          key.copy(try requiredOutput(outputs, "key"), to: left, count: count)
          value.copy(try requiredOutput(outputs, "value"), to: left, count: count)
        }
        let projectSeconds = ProcessInfo.processInfo.systemUptime - start
        var keys: [[String: NDArray]] = []
        for left in stride(from: 0, to: length, by: keyWidth) {
          var mask = STTTileTensor(keyWidth, 1)
          for i in min(keyWidth, length - left)..<keyWidth { mask.values[i] = -40000 }
          keys.append([
            "key": key.arrayTile(left, keyWidth), "value": value.arrayTile(left, keyWidth),
            "mask": mask.array(),
          ])
        }
        var next = STTTileTensor(2048, length)
        for left in stride(from: 0, to: length, by: queryWidth) {
          let queryArray = query.arrayTile(left, queryWidth)
          var merger = GraniteNARAttentionMerger(width: queryWidth)
          if computePolicy == .hybridAttention && keys.count >= 2 {
            var first = keys[0]
            first["query"] = queryArray
            let firstInputs = first
            let callStart = ProcessInfo.processInfo.systemUptime
            async let gpuOutput = run("attention", firstInputs, gpu: true)
            var otherOutputs: [[String: STTTileTensor]] = []
            for var inputs in keys.dropFirst() {
              inputs["query"] = queryArray
              otherOutputs.append(try await run("attention", inputs))
            }
            let ordered = try await [gpuOutput] + otherOutputs
            let mergeStart = ProcessInfo.processInfo.systemUptime
            attentionSeconds += mergeStart - callStart
            for output in ordered {
              merger.add(
                mean: try requiredOutput(output, "output").values,
                maximum: try requiredOutput(output, "maximum").values,
                mass: try requiredOutput(output, "mass").values)
            }
            mergeSeconds += ProcessInfo.processInfo.systemUptime - mergeStart
          } else {
            for var inputs in keys {
              inputs["query"] = queryArray
              let callStart = ProcessInfo.processInfo.systemUptime
              let output = try await run("attention", inputs)
              let mergeStart = ProcessInfo.processInfo.systemUptime
              attentionSeconds += mergeStart - callStart
              merger.add(
                mean: try requiredOutput(output, "output").values,
                maximum: try requiredOutput(output, "maximum").values,
                mass: try requiredOutput(output, "mass").values)
              mergeSeconds += ProcessInfo.processInfo.systemUptime - mergeStart
            }
          }
          let finishStart = ProcessInfo.processInfo.systemUptime
          let attended = STTTileTensor(
            STTFloatPacking.demote(merger.mean), 2048, queryWidth)
          let outputs = try await run(
            "editor_\(layer)",
            [
              "hidden": hidden.arrayTile(left, queryWidth),
              "attended": attended.array(),
            ], entry: "finish")
          next.copy(
            try requiredOutput(outputs, "output"), to: left,
            count: min(queryWidth, length - left))
          finishSeconds += ProcessInfo.processInfo.systemUptime - finishStart
        }
        guard next.values.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
        hidden = next
        times.append(ProcessInfo.processInfo.systemUptime - start)
        components.append([
          "project": projectSeconds, "attention_calls_and_readback": attentionSeconds,
          "host_softmax_merge": mergeSeconds, "finish": finishSeconds,
          "other": times.last! - projectSeconds - attentionSeconds - mergeSeconds - finishSeconds,
        ])
      }
      return (hidden, times, components)
    }

    private func editOnStream(
      _ initial: STTTileTensor, cosine: STTTileTensor,
      sine: STTTileTensor
    ) async throws -> (STTTileTensor, [Double], [[String: Double]]) {
      let width =
        bundle.specializedEditor
        ? try GraniteNARModelBundle.capacity(
          for: initial.count, buckets: bundle.editorPositionBuckets)
        : queryWidth
      try await selectShape(names: (0..<40).map { "editor_\($0)" }, capacity: width)
      editorShapeCounts[width, default: 0] += 1
      let start = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval(
        "GraniteNAR editor stream", id: signposter.makeSignpostID(),
        "active=\(initial.count) capacity=\(width)")
      defer { signposter.endInterval("GraniteNAR editor stream", interval) }
      let stream = ComputeStream()
      var hidden = InferenceFunction.AsyncValue(initial.arrayTile(0, width))
      let cos = InferenceFunction.AsyncValue(cosine.arrayTile(0, width))
      let sin = InferenceFunction.AsyncValue(sine.arrayTile(0, width))
      var padding = STTTileTensor(width, 1)
      for i in initial.count..<width { padding.values[i] = -40000 }
      let mask = InferenceFunction.AsyncValue(padding.array())
      var lastOutputs: [InferenceFunction.AsyncValue] = []
      func enqueue(_ key: String, _ inputs: [String: InferenceFunction.AsyncValue]) throws
        -> [String: InferenceFunction.AsyncValue]
      {
        guard let function = functions[key] else { throw STTError.missingOutput(key) }
        let outputs = try function.encode(inputs: inputs, to: stream)
        lastOutputs = Array(outputs.values)
        return outputs
      }
      do {
        for layer in 0..<40 {
          try Task.checkCancellation()
          let layerInterval =
            maximumEnqueuedEditorLayers == 1
            ? signposter.beginInterval(
              "GraniteNAR tile", id: signposter.makeSignpostID(),
              "editor_\(layer, privacy: .public)/stream-layer") : nil
          defer {
            if let layerInterval { signposter.endInterval("GraniteNAR tile", layerInterval) }
          }
          if fusedEditor {
            let name = "editor_\(layer)"
            let entry = name + "/" + bundle.entrypoint(for: name, capacity: width)
            guard
              let next = try enqueue(
                entry, ["hidden": hidden, "cos": cos, "sin": sin, "mask": mask])["output"]
            else {
              throw STTError.missingOutput(entry)
            }
            hidden = next
          } else {
            let project =
              splitEditorAssets ? "editor_\(layer)_project/main" : "editor_\(layer)/project"
            let finish =
              splitEditorAssets ? "editor_\(layer)_finish/main" : "editor_\(layer)/finish"
            let qkv = try enqueue(project, ["hidden": hidden, "cos": cos, "sin": sin])
            guard let q = qkv["query"], let k = qkv["key"], let v = qkv["value"] else {
              throw STTError.missingOutput(project)
            }
            let attention = try enqueue(
              "attention/main", ["query": q, "key": k, "value": v, "mask": mask])
            guard let attended = attention["output"] else {
              throw STTError.missingOutput("attention/output")
            }
            guard
              let next = try enqueue(finish, ["hidden": hidden, "attended": attended])["output"]
            else { throw STTError.missingOutput(finish) }
            hidden = next
          }
          if (layer + 1) % maximumEnqueuedEditorLayers == 0
            && (layer != 39 || maximumEnqueuedEditorLayers == 1)
          {
            // Bound in-flight buffers, preserving the same tensor and
            // every attention position. No Swift element-array copy.
            guard let ready = try await hidden.ndArray else {
              throw STTError.missingOutput("editor queue boundary")
            }
            hidden = InferenceFunction.AsyncValue(ready)
            lastOutputs = [hidden]
          }
        }
        guard let array = try await hidden.ndArray else {
          throw STTError.missingOutput("editor stream")
        }
        let output = STTTileTensor(array).tile(0, initial.count)
        guard output.values.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
        try Task.checkCancellation()
        return (output, [ProcessInfo.processInfo.systemUptime - start], [])
      } catch {
        // Drain the last submitted graph on this ordered stream before
        // releasing inputs. AsyncValue is Sendable; ComputeStream is not.
        for value in lastOutputs { _ = try? await value.ndArray }
        throw error
      }
    }

  }

#endif
