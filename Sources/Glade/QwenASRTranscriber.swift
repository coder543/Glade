#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import os

  /// Batched autoregressive decoding reuses weights while retaining independent
  /// utterance state. Only newly generated KV positions return to the host.
  public actor QwenASRTranscriber: STTBatchTranscribing {
    public nonisolated let bundle: QwenASRModelBundle
    private struct Prompts: Decodable {
      let prefix, suffix: [Int]
      let languages: [String: [Int]]
    }
    private let frontend: QwenAlignmentFeatures
    private let decoder: STTTokenDecoder
    private let embeddings: Data
    private let prompts: Prompts
    private let language: String?
    private let placement: QwenASRDecoderPlacement
    private let progress: (@Sendable (STTPreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private let diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private let memoryCheckpoint: (@Sendable (String) -> Void)?
    private var functions: [String: InferenceFunction] = [:]
    private var cacheKeys: [NDArray] = [], cacheValues: [NDArray] = []
    private var prefillKeys: [NDArray] = [], prefillValues: [NDArray] = []
    private var cacheBatch = 0, cacheContext = 0
    private var busy = false
    private let signposter = OSSignposter(subsystem: "Glade", category: "QwenASR")
    private let logger = Logger(subsystem: "Glade", category: "QwenASR")
    public nonisolated var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public nonisolated var maximumChunkSeconds: Double { bundle.maximumAudioSeconds }
    public nonisolated var recordingBatchSize: Int { bundle.decoderBatches.last! }
    public nonisolated var recordingFixedChunks: Bool { true }
    public nonisolated var recordingPauseDetectorDirectory: URL? { bundle.directory }

    public init(
      bundle: QwenASRModelBundle, language: GladeLanguage? = nil,
      decoderPlacement: QwenASRDecoderPlacement = .ane,
      preparationProgress: (@Sendable (STTPreparationProgress) async -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil,
      memoryCheckpoint: (@Sendable (String) -> Void)? = nil
    ) throws {
      self.bundle = bundle
      self.language = language.flatMap { $0.isAutomatic ? nil : ($0.code == "tl" ? "fil" : $0.code) }
      placement = decoderPlacement
      guard !bundle.gpuSDPADecoder || decoderPlacement == .gpu else {
        throw STTError.unsupportedConfiguration("this experimental Qwen decoder requires GPU placement")
      }
      guard bundle.textBlockSize == nil || decoderPlacement == .ane else {
        throw STTError.unsupportedConfiguration("shared Qwen text blocks currently require ANE placement")
      }
      progress = preparationProgress
      timing = stageTiming
      diagnostic = diagnosticOutput
      self.memoryCheckpoint = memoryCheckpoint
      memoryCheckpoint?("init_start")
      frontend = try QwenAlignmentFeatures(directory: bundle.directory)
      memoryCheckpoint?("init_frontend")
      decoder = try STTTokenDecoder(
        data: Data(contentsOf: bundle.directory.appendingPathComponent("tokenizer.json")))
      memoryCheckpoint?("init_tokenizer")
      prompts = try BundleJSON.decode(Prompts.self, directory: bundle.directory, file: "prompts.json")
      embeddings = try Data(
        contentsOf: bundle.directory.appendingPathComponent("embeddings.f16"),
        options: .mappedIfSafe)
      memoryCheckpoint?("init_embeddings")
      if let language = self.language, prompts.languages[language] == nil {
        throw STTError.unsupportedLanguage("unsupported Qwen language hint \(language)")
      }
      guard embeddings.count == bundle.vocabularySize * 2048 * 2,
        prompts.prefix.allSatisfy({ (0..<bundle.vocabularySize).contains($0) }),
        prompts.suffix.allSatisfy({ (0..<bundle.vocabularySize).contains($0) }),
        prompts.languages.values.flatMap({ $0 }).allSatisfy({
          (0..<bundle.vocabularySize).contains($0)
        })
      else {
        throw STTError.invalidBundle("invalid Qwen embeddings or prompt")
      }
    }

    public func unload() async {
      functions.removeAll()
      cacheKeys.removeAll()
      cacheValues.removeAll()
      prefillKeys.removeAll()
      prefillValues.removeAll()
      cacheBatch = 0
      cacheContext = 0
      memoryCheckpoint?("unloaded_functions")
    }
    public func prepare() async throws {
      try requireIdle(&busy, STTError.busy)
      defer { busy = false }
      try await prepareFunctions()
    }

    private func prepareFunctions() async throws {
      let names = bundle.modelNames
      for (index, name) in names.enumerated() {
        let prefillStage = bundle.textAssetNames.firstIndex(of: name)
        let decoderStage = bundle.decoderAssetNames.firstIndex(of: name)
        let logicalName = decoderStage.map { "text_\($0)" } ?? name
        var entries: [String] =
          prefillStage != nil && bundle.textBlockSize == nil ? ["prefill"] : []
        if decoderStage != nil {
          entries += bundle.decoderBatches.flatMap { batch in
            bundle.decoderContextBuckets.map { bundle.decodeEntry(batch: batch, context: $0) }
          }
        } else if name == "head" {
          entries = bundle.decoderBatches.map { "batch_\($0)" }
        } else if prefillStage == nil {
          entries = ["main"]
        }
        let phases: [(names: [String], unit: ComputeUnitKind)]
        if placement == .gpu && prefillStage != nil && decoderStage != nil {
          phases = [(["prefill"], .neuralEngine), (Array(entries.dropFirst()), .gpu)]
        } else {
          phases = [
            (
              entries,
              placement == .gpu && (name == "head" || decoderStage != nil) ? .gpu : .neuralEngine
            )
          ]
        }
        if entries.allSatisfy({ functions[logicalName + "/" + $0] != nil }) { continue }
        let start = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: index, totalAssets: names.count,
            functionCount: entries.count, phase: .starting, seconds: 0))
        let progress = progress
        let functionCount = entries.count
        let memoryCheckpoint = memoryCheckpoint
        let onLoad: (@Sendable (String) -> Void)?
        if let memoryCheckpoint {
          onLoad = { event in memoryCheckpoint("prepare_" + name + "/" + event) }
        } else {
          onLoad = nil
        }
        for phase in phases {
          let loaded = try await CoreAIModelAsset.loadFunctions(
            asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
            options: SpecializationOptions(preferredComputeUnitKind: phase.unit),
            names: phase.names,
            onLoad: onLoad,
            onRetry: { detail in
              await progress?(
                .init(
                  asset: name, completedAssets: index, totalAssets: names.count,
                  functionCount: functionCount, phase: .retrying,
                  seconds: ProcessInfo.processInfo.systemUptime - start, detail: detail))
            })
          for (entry, function) in loaded { functions[logicalName + "/" + entry] = function }
        }
        let seconds = ProcessInfo.processInfo.systemUptime - start
        timing?("prepare_" + name, seconds)
        memoryCheckpoint?("prepare_" + name + "/complete")
        await progress?(
          .init(
            asset: name, completedAssets: index + 1, totalAssets: names.count,
            functionCount: entries.count, phase: .ready, seconds: seconds))
      }
    }

    public func transcribe(pcm pcm16k: STTMono16kPCM) async throws -> STTTranscript {
      try await transcribeBatch(pcm: [pcm16k])[0]
    }

    public func transcribeBatch(pcm pcm16k: [STTMono16kPCM]) async throws -> [STTTranscript] {
      let pcm = pcm16k.map(\.samples)
      guard !busy else { throw STTError.busy }
      guard !pcm.isEmpty,
        let batch = bundle.decoderBatches.first(where: { $0 >= pcm.count }),
        pcm.allSatisfy({ !$0.isEmpty && Double($0.count) / 16000 <= maximumAudioSeconds })
      else {
        throw STTError.invalidInput("invalid Qwen3-ASR batch or duration")
      }
      busy = true
      defer { busy = false }
      try await prepareFunctions()
      memoryCheckpoint?("batch_start_\(batch)")
      let stages = bundle.stageBoundaries.count - 1
      let prefill = bundle.prefillCapacity
      let initialContext = bundle.decoderContextBuckets[0]
      // Keep the grown cache for another batch of the same size. Recreating
      // the smaller cache can overlap buffers still held by Core AI functions.
      var context = cacheBatch == batch ? cacheContext : initialContext
      // Core AI retains each function's previous input backing buffers until
      // its next invocation. Reuse the same cache rather than allocating a
      // second complete batch before those buffers can be released. Prefill
      // overwrites every valid prefix; attention masks exclude old history.
      if cacheBatch != batch || cacheContext != context {
        logCacheAllocation(batch: batch, context: context)
        cacheKeys.removeAll()
        cacheValues.removeAll()
        for stage in 0..<stages {
          let channels = (bundle.stageBoundaries[stage + 1] - bundle.stageBoundaries[stage]) * 1024
          cacheKeys.append(Self.zeros([1, channels, batch, context]))
          cacheValues.append(Self.zeros([1, channels, batch, context]))
          memoryCheckpoint?("cache_allocated_\(stage)")
        }
        cacheBatch = batch
        cacheContext = context
      } else {
        memoryCheckpoint?("cache_reused")
      }
      if bundle.textBlockSize != nil, batch > 1, prefillKeys.isEmpty {
        // Contiguous single-lane inputs avoid Core AI's expensive packing
        // of strided views into the full batch cache. Prefixes fit in the
        // smallest context even after the decoder has grown its cache.
        for stage in 0..<stages {
          let channels = (bundle.stageBoundaries[stage + 1] - bundle.stageBoundaries[stage]) * 1024
          prefillKeys.append(Self.zeros([1, channels, 1, initialContext]))
          prefillValues.append(Self.zeros([1, channels, 1, initialContext]))
        }
        memoryCheckpoint?("prefill_cache_allocated")
      } else if batch == 1, !prefillKeys.isEmpty {
        prefillKeys.removeAll()
        prefillValues.removeAll()
      }
      var prefixCounts: [Int] = []
      var last = STTTileTensor(2048, batch)
      let causal = bundle.textBlockSize == nil ? Self.causal(prefill) : nil
      let rotary =
        bundle.textBlockSize == nil
        ? Self.rotary(positions: Array(0..<prefill), theta: bundle.ropeTheta) : nil
      for (lane, samples) in pcm.enumerated() {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        let features = try frontend.extract(samples)
        timing?("frontend", ProcessInfo.processInfo.systemUptime - start)
        try diagnostic?("features", features.values)
        let audio = try await encode(features)
        let hint = language.flatMap { prompts.languages[$0] } ?? []
        let ids =
          prompts.prefix + Array(repeating: bundle.audioToken, count: audio.count) + prompts.suffix
          + hint
        guard ids.count <= prefill else { throw STTError.inputTooLong }
        prefixCounts.append(ids.count)
        var input = STTTileTensor(2048, prefill)
        embeddings.withUnsafeBytes { bytes in
          let table = bytes.bindMemory(to: Float16.self)
          for (position, id) in ids.enumerated() where id != bundle.audioToken {
            for channel in 0..<2048 {
              input.values[channel * prefill + position] = table[id * 2048 + channel]
            }
          }
        }
        input.copy(audio, to: prompts.prefix.count, count: audio.count)
        if let block = bundle.textBlockSize {
          for first in stride(from: 0, to: ids.count, by: block) {
            let count = min(block, ids.count - first)
            let hidden = try await runTextBlock(
              input.arrayTile(first, block), first: first,
              count: count, context: batch == 1 ? context : initialContext, lane: lane,
              phase: "prefill")
            if first + count == ids.count {
              let final = STTTileTensor(hidden)
              for channel in 0..<2048 {
                last.values[channel * batch + lane] = final.values[channel * block + count - 1]
              }
            }
          }
          if batch > 1 {
            for stage in 0..<stages {
              Self.append(
                prefillKeys[stage], to: &cacheKeys[stage], lane: lane, position: 0, count: ids.count
              )
              Self.append(
                prefillValues[stage], to: &cacheValues[stage], lane: lane, position: 0,
                count: ids.count)
            }
            memoryCheckpoint?("prefill_lane_\(lane)/copied_prefix")
          }
          continue
        }
        var hidden = input.array()
        for stage in 0..<stages {
          var result = try await run(
            "text_\(stage)", entry: "prefill",
            inputs: ["hidden": hidden, "cos": rotary!.0, "sin": rotary!.1, "mask": causal!])
          guard let h = result.remove("hidden")?.ndArray, let k = result.remove("keys")?.ndArray,
            let v = result.remove("values")?.ndArray
          else {
            throw STTError.missingOutput("Qwen prefill")
          }
          Self.append(k, to: &cacheKeys[stage], lane: lane, position: 0, count: ids.count)
          Self.append(v, to: &cacheValues[stage], lane: lane, position: 0, count: ids.count)
          hidden = h
          memoryCheckpoint?("prefill_lane_\(lane)/stage_\(stage)")
          try diagnostic?("text_\(stage)_prefill", STTTileTensor(h).values.map(Float.init))
        }
        let final = STTTileTensor(hidden)
        for channel in 0..<2048 {
          last.values[channel * batch + lane] = final.values[channel * prefill + ids.count - 1]
        }
      }
      var next = try await decisions(last.array(), batch: batch)
      try diagnostic?("prefill_decisions", next.map(Float.init))
      memoryCheckpoint?("prefill_complete")
      var tokens = [[Int]](repeating: [], count: pcm.count)
      var finished = [Bool](repeating: false, count: pcm.count)
      for step in 0..<(bundle.contextCapacity - prefill) {
        try Task.checkCancellation()
        for lane in pcm.indices where !finished[lane] {
          tokens[lane].append(next[lane])
          finished[lane] = bundle.eosTokens.contains(next[lane])
        }
        if finished.allSatisfy({ $0 }) { break }
        var input = STTTileTensor(2048, batch)
        embeddings.withUnsafeBytes { bytes in
          let table = bytes.bindMemory(to: Float16.self)
          for lane in pcm.indices {
            for channel in 0..<2048 {
              input.values[channel * batch + lane] = table[next[lane] * 2048 + channel]
            }
          }
        }
        let positions = (0..<batch).map { $0 < pcm.count ? prefixCounts[$0] + step : 0 }
        if bundle.compactCache, positions.max()! >= context {
          guard let larger = bundle.decoderContextBuckets.first(where: { $0 > positions.max()! })
          else {
            throw STTError.inputTooLong
          }
          logCacheAllocation(batch: batch, context: larger)
          for stage in 0..<stages {
            cacheKeys[stage] = Self.expanded(cacheKeys[stage], context: larger)
            cacheValues[stage] = Self.expanded(cacheValues[stage], context: larger)
          }
          context = larger
          cacheContext = context
        }
        if let block = bundle.textBlockSize, batch == 1 {
          var blocked = STTTileTensor(2048, block)
          for channel in 0..<2048 { blocked.values[channel * block] = input.values[channel] }
          let hidden = try await runTextBlock(
            blocked.array(), first: positions[0], count: 1,
            context: context, phase: "decode")
          let final = STTTileTensor(hidden)
          var single = STTTileTensor(2048, 1)
          for channel in 0..<2048 { single.values[channel] = final.values[channel * block] }
          next = try await decisions(single.array(), batch: 1)
          if step == 0 { try diagnostic?("decode_first_decisions", next.map(Float.init)) }
          continue
        }
        let projectionWidth = bundle.textBlockSize ?? batch
        let rotaryPositions = positions + [Int](repeating: 0, count: projectionWidth - batch)
        let rotary = Self.rotary(positions: rotaryPositions, theta: bundle.ropeTheta)
        var mask = [Float16](repeating: -40000, count: (context + 1) * batch)
        for lane in pcm.indices {
          if bundle.compactCache {
            for key in 0..<positions[lane] { mask[key * batch + lane] = 0 }
          } else {
            for key in 0..<prefixCounts[lane] { mask[key * batch + lane] = 0 }
            for key in prefill..<(prefill + step) { mask[key * batch + lane] = 0 }
          }
          mask[context * batch + lane] = 0
        }
        let maskArray = STTTileTensor(mask, context + 1, batch).array(shape: [
          1, context + 1, batch, 1,
        ])
        var hidden: NDArray
        if projectionWidth == batch {
          hidden = input.array()
        } else {
          var projectedInput = STTTileTensor(2048, projectionWidth)
          projectedInput.copy(input, to: 0, count: batch)
          hidden = projectedInput.array()
        }
        for stage in 0..<stages {
          if step == 0, batch == 1, let diagnostic {
            try diagnostic(
              "text_\(stage)_decode_prefix_keys",
              Self.prefix(cacheKeys[stage], count: prefixCounts[0]))
            try diagnostic(
              "text_\(stage)_decode_prefix_values",
              Self.prefix(cacheValues[stage], count: prefixCounts[0]))
          }
          let oldKeys =
            step == 0 && memoryCheckpoint != nil ? Self.storageAddress(cacheKeys[stage]) : nil
          let oldValues =
            step == 0 && memoryCheckpoint != nil ? Self.storageAddress(cacheValues[stage]) : nil
          var result = try await run(
            "text_\(stage)", entry: bundle.decodeEntry(batch: batch, context: context),
            inputs: [
              "hidden": hidden, "cos": rotary.0, "sin": rotary.1, "mask": maskArray,
              "keys": cacheKeys[stage], "values": cacheValues[stage],
            ])
          if step == 0 { memoryCheckpoint?("decode_first/stage_\(stage)/returned") }
          guard let h = result.remove("hidden")?.ndArray, let k = result.remove("keys")?.ndArray,
            let v = result.remove("values")?.ndArray
          else {
            throw STTError.missingOutput("Qwen decode")
          }
          let locations =
            bundle.compactCache ? positions : [Int](repeating: prefill + step, count: batch)
          Self.appendStep(k, to: &cacheKeys[stage], positions: locations)
          Self.appendStep(v, to: &cacheValues[stage], positions: locations)
          if step == 0, let diagnostic {
            try diagnostic(
              "text_\(stage)_decode_first", STTTileTensor(h).values.map(Float.init))
            try diagnostic(
              "text_\(stage)_decode_first_keys", STTTileTensor(k).values.map(Float.init))
            try diagnostic(
              "text_\(stage)_decode_first_values", STTTileTensor(v).values.map(Float.init))
          }
          if let oldKeys, let oldValues {
            let keyCopied = oldKeys != Self.storageAddress(cacheKeys[stage])
            let valueCopied = oldValues != Self.storageAddress(cacheValues[stage])
            memoryCheckpoint?(
              "decode_first/stage_\(stage)/appended_key_copied_\(keyCopied)_value_copied_\(valueCopied)"
            )
          }
          hidden = h
        }
        let decisionInput =
          projectionWidth == batch ? hidden : STTTileTensor(hidden).arrayTile(0, batch)
        next = try await decisions(decisionInput, batch: batch)
        if step == 0 { try diagnostic?("decode_first_decisions", next.map(Float.init)) }
      }
      guard finished.allSatisfy({ $0 }) else {
        throw STTError.editorCapacityExceeded(
          required: bundle.contextCapacity + 1, capacity: bundle.contextCapacity)
      }
      memoryCheckpoint?("batch_complete")
      return try pcm.indices.map { lane in
        let ids = tokens[lane]
        let first = ids.firstIndex(of: bundle.transcriptToken).map { $0 + 1 } ?? 0
        let text = try decoder.decode(Array(ids.dropFirst(first))).trimmingCharacters(
          in: .whitespacesAndNewlines)
        return STTTranscript(
          text: text, tokenIDs: ids, audioSeconds: Double(pcm[lane].count) / 16000)
      }
    }

    private func runTextBlock(
      _ input: NDArray, first: Int, count: Int, context: Int, lane: Int = 0, phase: String
    ) async throws -> NDArray {
      guard let block = bundle.textBlockSize, lane >= 0, lane < cacheBatch,
        count > 0, count <= block, first + count <= context
      else {
        throw STTError.invalidState("invalid Qwen text block")
      }
      let rotary = Self.rotary(positions: Array(first..<first + block), theta: bundle.ropeTheta)
      let mask = Self.blockCausal(prefix: first, context: context, block: block)
      var hidden = input
      for stage in cacheKeys.indices {
        var result = try await run(
          "text_\(stage)", entry: bundle.decodeEntry(batch: 1, context: context),
          timingEntry: phase,
          inputs: [
            "hidden": hidden, "cos": rotary.0, "sin": rotary.1, "mask": mask,
            "keys": cacheBatch == 1 ? cacheKeys[stage] : prefillKeys[stage],
            "values": cacheBatch == 1 ? cacheValues[stage] : prefillValues[stage],
          ])
        guard let h = result.remove("hidden")?.ndArray, let k = result.remove("keys")?.ndArray,
          let v = result.remove("values")?.ndArray
        else { throw STTError.missingOutput("Qwen text block") }
        if cacheBatch == 1 {
          Self.append(k, to: &cacheKeys[stage], lane: lane, position: first, count: count)
          Self.append(v, to: &cacheValues[stage], lane: lane, position: first, count: count)
        } else {
          Self.append(k, to: &prefillKeys[stage], lane: 0, position: first, count: count)
          Self.append(v, to: &prefillValues[stage], lane: 0, position: first, count: count)
        }
        hidden = h
      }
      return hidden
    }

    private func encode(_ features: QwenAlignmentFeatures.Output) async throws -> STTTileTensor {
      var projected = STTTileTensor(1024, features.audioPositions)
      let windows = features.paddedFrames / 100
      for first in stride(from: 0, to: windows, by: bundle.cnnBatch) {
        var input = [Float16](repeating: 0, count: bundle.cnnBatch * 128 * 100)
        for lane in 0..<min(bundle.cnnBatch, windows - first) {
          for c in 0..<128 {
            for t in 0..<100 {
              input[(lane * 128 + c) * 100 + t] = Float16(
                features.values[c * features.paddedFrames + (first + lane) * 100 + t])
            }
          }
        }
        let packed = STTTileTensor(input, 128, bundle.cnnBatch * 100).array(shape: [
          bundle.cnnBatch, 1, 128, 100,
        ])
        var result = try await run("subsampling", inputs: ["mel": packed])
        guard let output = result.remove("hidden")?.ndArray else {
          throw STTError.missingOutput("Qwen subsampling")
        }
        let tile = STTTileTensor(output)
        projected.copy(
          tile, to: first * 13, count: min(tile.count, features.audioPositions - first * 13))
      }
      try diagnostic?("audio_input", projected.values.map(Float.init))
      var encoded = STTTileTensor(2048, features.audioPositions)
      for first in stride(from: 0, to: features.audioPositions, by: 104) {
        let count = min(104, features.audioPositions - first)
        var valid = STTTileTensor(1, bundle.audioCapacity)
        for i in 0..<count { valid.values[i] = 1 }
        var result = try await run(
          "audio",
          inputs: [
            "hidden": projected.arrayTile(first, bundle.audioCapacity), "valid": valid.array(),
          ])
        guard let output = result.remove("hidden")?.ndArray else {
          throw STTError.missingOutput("Qwen audio encoder")
        }
        encoded.copy(STTTileTensor(output), to: first, count: count)
      }
      guard encoded.values.allSatisfy(\.isFinite) else { throw STTError.nonfiniteOutput }
      try diagnostic?("audio_output", encoded.values.map(Float.init))
      return encoded
    }

    private func decisions(_ hidden: NDArray, batch: Int) async throws -> [Int] {
      var result = try await run("head", entry: "batch_\(batch)", inputs: ["hidden": hidden])
      guard let output = result.remove("decisions")?.ndArray else {
        throw STTError.missingOutput("Qwen vocabulary head")
      }
      let values = STTTileTensor(output)
      return try (0..<batch).map { lane in
        var best = -Float.infinity
        var token = 0
        for part in 0..<bundle.headPartitions {
          let score = Float(values.values[part * batch + lane])
          let local = Float(values.values[(part + bundle.headPartitions) * batch + lane])
          guard score.isFinite, local.isFinite, local >= 0, local < 2048, local.rounded() == local
          else { throw STTError.nonfiniteOutput }
          if score > best {
            best = score
            token = part * 2048 + Int(local)
          }
        }
        guard token < bundle.vocabularySize else {
          throw STTError.stageFailed("Qwen3-ASR", "head returned an invalid token ID")
        }
        return token
      }
    }

    private func run(
      _ name: String, entry: String = "main", timingEntry: String? = nil, inputs: [String: NDArray]
    ) async throws -> InferenceFunction.Outputs {
      try Task.checkCancellation()
      guard let function = functions[name + "/" + entry] else {
        throw STTError.missingOutput(name + "/" + entry)
      }
      let start = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval(
        "Qwen ASR graph", id: signposter.makeSignpostID(),
        "\(name, privacy: .public) \(entry, privacy: .public)")
      defer { signposter.endInterval("Qwen ASR graph", interval) }
      let result = try await function.run(inputs: inputs)
      timing?(name + "/" + (timingEntry ?? entry), ProcessInfo.processInfo.systemUptime - start)
      return result
    }

    private func logCacheAllocation(batch: Int, context: Int) {
      #if os(iOS)
        let availableMiB = os_proc_available_memory() / (1024 * 1024)
        logger.notice(
          "Allocating Qwen cache for batch \(batch, privacy: .public), context \(context, privacy: .public); process headroom \(availableMiB, privacy: .public) MiB"
        )
      #endif
    }

    private static func zeros(_ shape: [Int]) -> NDArray {
      var result = NDArray(shape: shape, scalarType: .float16)
      result.mutableView(as: Float16.self).withUnsafeMutablePointer { pointer, shape, strides in
        for b in 0..<shape[0] {
          for c in 0..<shape[1] {
            for lane in 0..<shape[2] {
              let row = pointer + b * strides[0] + c * strides[1] + lane * strides[2]
              if strides[3] == 1 {
                row.update(repeating: 0, count: shape[3])
              } else {
                for t in 0..<shape[3] { row[t * strides[3]] = 0 }
              }
            }
          }
        }
      }
      return result
    }
    private static func storageAddress(_ array: NDArray) -> UInt {
      array.view(as: Float16.self).withUnsafePointer { pointer, _, _ in UInt(bitPattern: pointer) }
    }
    private static func prefix(_ array: NDArray, count: Int) -> [Float] {
      array.view(as: Float16.self).withUnsafePointer { pointer, shape, strides in
        (0..<(shape[1] * count)).map { index in
          Float(pointer[(index / count) * strides[1] + (index % count) * strides[3]])
        }
      }
    }
    private static func causal(_ capacity: Int) -> NDArray {
      var result = STTTileTensor(capacity, capacity)
      for key in 0..<capacity {
        for query in 0..<key { result.values[key * capacity + query] = -40000 }
      }
      return result.array()
    }
    static func blockCausal(prefix: Int, context: Int, block: Int) -> NDArray {
      var result = STTTileTensor(context + block, block)
      for key in prefix..<context {
        for query in 0..<block { result.values[key * block + query] = -40000 }
      }
      for key in 0..<block {
        for query in 0..<key { result.values[(context + key) * block + query] = -40000 }
      }
      return result.array()
    }
    private static func rotary(positions: [Int], theta: Double) -> (NDArray, NDArray) {
      var cos = STTTileTensor(128, positions.count)
      var sin = cos
      for channel in 0..<128 {
        let inverse = Float(1 / pow(theta, Double(2 * (channel % 64)) / 128))
        for (index, position) in positions.enumerated() {
          let angle = Float(position) * inverse
          cos.values[channel * positions.count + index] = Float16(cosf(angle))
          sin.values[channel * positions.count + index] = Float16(sinf(angle))
        }
      }
      return (cos.array(), sin.array())
    }
    private static func append(
      _ source: NDArray, to destination: inout NDArray, lane: Int, position: Int, count: Int
    ) {
      source.view(as: Float16.self).withUnsafePointer { src, shape, ss in
        destination.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for channel in 0..<shape[1] {
            for t in 0..<count {
              dst[channel * ds[1] + lane * ds[2] + (position + t) * ds[3]] =
                src[channel * ss[1] + t * ss[3]]
            }
          }
        }
      }
    }
    private static func appendStep(
      _ source: NDArray, to destination: inout NDArray, positions: [Int]
    ) {
      source.view(as: Float16.self).withUnsafePointer { src, shape, ss in
        destination.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for channel in 0..<shape[1] {
            for lane in 0..<shape[3] {
              dst[channel * ds[1] + lane * ds[2] + positions[lane] * ds[3]] =
                src[channel * ss[1] + lane * ss[3]]
            }
          }
        }
      }
    }
    static func expanded(_ source: NDArray, context: Int) -> NDArray {
      let shape = source.shape
      var result = zeros([shape[0], shape[1], shape[2], context])
      source.view(as: Float16.self).withUnsafePointer { src, shape, ss in
        result.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for channel in 0..<shape[1] {
            for lane in 0..<shape[2] {
              let a = src + channel * ss[1] + lane * ss[2]
              let b = dst + channel * ds[1] + lane * ds[2]
              if ss[3] == 1 && ds[3] == 1 {
                b.update(from: a, count: shape[3])
              } else {
                for t in 0..<shape[3] { b[t * ds[3]] = a[t * ss[3]] }
              }
            }
          }
        }
      }
      return result
    }
  }
#endif
