#if canImport(CoreAI)
  import CoreAI
  import Foundation
  import NaturalLanguage
  import os

  public struct QwenAlignmentResult: Sendable, Codable {
    public let words: [STTWordTiming]
    public let timestampClasses: [Int]
    public let inputTokenIDs: [Int]
    public let audioPositions: Int
    public let textCapacity: Int
  }

  /// A parallel forced-alignment pass over known audio and supplied words.
  /// This model does not recognize, replace or generate the transcript text.
  public actor QwenForcedAligner: STTForcedAligning {
    public var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
    public let bundle: QwenForcedAlignerBundle
    private let frontend: QwenAlignmentFeatures
    private let tokenizer: ByteLevelBPETokenizer
    private let embeddings: Data
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private let progress: (@Sendable (GranitePreparationProgress) async -> Void)?
    private let timing: (@Sendable (String, Double) -> Void)?
    private var diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "QwenForcedAligner")

    public init(
      bundle: QwenForcedAlignerBundle,
      preparationProgress: (@Sendable (GranitePreparationProgress) async -> Void)? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      self.bundle = bundle
      progress = preparationProgress
      timing = stageTiming
      diagnostic = diagnosticOutput
      frontend = try QwenAlignmentFeatures(directory: bundle.directory)
      tokenizer = try ByteLevelBPETokenizer(
        data: Data(contentsOf: bundle.directory.appendingPathComponent("tokenizer.json")),
        pattern: ByteLevelBPETokenizer.qwenPattern)
      embeddings = try Data(
        contentsOf: bundle.directory.appendingPathComponent("embeddings.f16"),
        options: .mappedIfSafe)
      guard embeddings.count == bundle.vocabularySize * 1024 * 2 else {
        throw GraniteError.invalidBundle("Qwen embedding table length mismatch")
      }
    }

    public func unload() throws {
      guard !busy else { throw GraniteError.invalidBundle("Qwen alignment is in progress") }
      functions.removeAll()
    }

    public func setDiagnosticOutput(_ output: (@Sendable (String, [Float]) throws -> Void)?) throws
    {
      guard !busy else { throw GraniteError.invalidBundle("Qwen alignment is in progress") }
      diagnostic = output
    }

    public func wordTimings(pcm: [Float], transcript: String, language: String) async throws
      -> [STTWordTiming]
    {
      if ["ja", "ko"].contains(language) {
        // Qwen accepts arbitrary supplied alignment units. Use Apple's
        // public word segmentation; do not claim it duplicates nagisa/soynlp.
        let tokenizer = NLTokenizer(unit: .word)
        tokenizer.setLanguage(NLLanguage(rawValue: language))
        tokenizer.string = transcript
        var ranges: [Range<String.Index>] = []
        tokenizer.enumerateTokens(in: transcript.startIndex..<transcript.endIndex) { range, _ in
          ranges.append(range)
          return true
        }
        guard !ranges.isEmpty else { return [] }
        let units = ranges.map { String(transcript[$0]) }
        let aligned = try await align(pcm: pcm, words: units, language: language).words
        return ranges.indices.map { index in
          let end = index + 1 < ranges.count ? ranges[index + 1].lowerBound : transcript.endIndex
          let first = index == 0 ? transcript.startIndex : ranges[index].lowerBound
          return STTWordTiming(
            text: String(transcript[first..<end]).trimmingCharacters(in: .whitespacesAndNewlines),
            startSeconds: aligned[index].startSeconds, endSeconds: aligned[index].endSeconds)
        }
      }
      let display = QwenAlignmentText.displayWords(transcript)
      guard !display.isEmpty else { return [] }
      let aligned = try await align(pcm: pcm, transcript: transcript, language: language).words
      guard aligned.count == display.count else {
        throw GraniteError.invalidBundle("Qwen display-word count mismatch")
      }
      return zip(display, aligned).map {
        STTWordTiming(text: $0, startSeconds: $1.startSeconds, endSeconds: $1.endSeconds)
      }
    }

    public func isLanguageQualified(_ language: String) -> Bool {
      (bundle.supportedLocales + bundle.qualifiedAdditionalLocales).contains(language)
    }

    public func prepare() async throws {
      guard !busy else { throw GraniteError.invalidBundle("Qwen alignment is in progress") }
      busy = true
      defer { busy = false }
      try await prepareFunctions()
    }

    private func prepareFunctions() async throws {
      let names =
        ["subsampling", "audio"] + (0..<(bundle.stageBoundaries.count - 1)).map { "text_\($0)" } + [
          "head"
        ]
      for (index, name) in names.enumerated() {
        let entries =
          name.hasPrefix("text_")
          ? bundle.textCapacities.map { "positions_\($0)" }
            + (bundle.prefillCapacity > 0 ? ["prefill_\(bundle.prefillCapacity)"] : []) : ["main"]
        if entries.allSatisfy({ functions[name + "/" + $0] != nil }) { continue }
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        await progress?(
          .init(
            asset: name, completedAssets: index, totalAssets: names.count,
            functionCount: entries.count, phase: .starting, seconds: 0))
        let asset = try CoreAIModelAsset.required(in: bundle.directory, named: name)
        let progress = progress
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: asset,
          options: SpecializationOptions(preferredComputeUnitKind: .neuralEngine), names: entries,
          onRetry: { detail in
            await progress?(
              .init(
                asset: name, completedAssets: index, totalAssets: names.count,
                functionCount: entries.count, phase: .retrying,
                seconds: ProcessInfo.processInfo.systemUptime - start, detail: detail))
          })
        for (entry, function) in loaded { functions[name + "/" + entry] = function }
        let seconds = ProcessInfo.processInfo.systemUptime - start
        timing?("prepare_" + name, seconds)
        await progress?(
          .init(
            asset: name, completedAssets: index + 1, totalAssets: names.count,
            functionCount: entries.count, phase: .ready, seconds: seconds))
      }
    }

    public func align(pcm: [Float], transcript: String, language: String = "en") async throws
      -> QwenAlignmentResult
    {
      guard !["ja", "ko"].contains(language) else {
        throw GraniteError.invalidBundle(
          "Japanese/Korean alignment requires explicitly segmented words")
      }
      return try await align(
        pcm: pcm, words: QwenAlignmentText.words(transcript), language: language)
    }

    /// Explicit words support language-specific segmentation chosen by the caller.
    /// Words are concatenated with Qwen's two timestamp markers, without spaces.
    public func align(pcm: [Float], words: [String], language: String = "en") async throws
      -> QwenAlignmentResult
    {
      guard !busy else { throw GraniteError.invalidBundle("Qwen alignment is already running") }
      guard !language.isEmpty, !pcm.isEmpty,
        Double(pcm.count) / 16000 <= bundle.maximumAudioSeconds,
        !words.isEmpty, words.allSatisfy({ !$0.isEmpty && !$0.contains(where: \.isWhitespace) })
      else {
        throw GraniteError.invalidBundle("invalid Qwen audio, words or language")
      }
      busy = true
      defer { busy = false }
      try await prepareFunctions()
      let interval = signposter.beginInterval("Qwen alignment", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Qwen alignment", interval) }
      var start = ProcessInfo.processInfo.systemUptime
      let features = try frontend.extract(pcm)
      timing?("features", ProcessInfo.processInfo.systemUptime - start)
      try diagnostic?("features", features.values)
      var ids =
        [bundle.audioStartToken]
        + Array(repeating: bundle.audioToken, count: features.audioPositions) + [
          bundle.audioEndToken
        ]
      var timestampPositions: [Int] = []
      for word in words {
        ids += try tokenizer.encode(word)
        timestampPositions += [ids.count, ids.count + 1]
        ids += [bundle.timestampToken, bundle.timestampToken]
      }
      let dense = bundle.textCapacities.first(where: { $0 >= ids.count })
      guard dense != nil || (bundle.prefillCapacity > 0 && ids.count <= bundle.contextCapacity)
      else {
        throw GraniteError.invalidBundle(
          "Qwen audio and transcript need \(ids.count) positions; bundle maximum is \(bundle.contextCapacity)"
        )
      }
      let capacity =
        dense
        ?? ((ids.count + bundle.prefillCapacity - 1) / bundle.prefillCapacity
          * bundle.prefillCapacity)
      guard ids.allSatisfy({ (0..<bundle.vocabularySize).contains($0) }) else {
        throw GraniteError.invalidBundle("Qwen tokenizer ID is outside its embedding vocabulary")
      }
      let audio = try await encode(features)
      start = ProcessInfo.processInfo.systemUptime
      var hidden = GraniteTileTensor(1024, capacity)
      embeddings.withUnsafeBytes { raw in
        let table = raw.bindMemory(to: Float16.self)
        for (position, id) in ids.enumerated() where id != bundle.audioToken {
          for c in 0..<1024 { hidden.values[c * capacity + position] = table[id * 1024 + c] }
        }
      }
      hidden.copy(audio, to: 1, count: audio.count)
      try diagnostic?("text_0_input", hidden.values.map(Float.init))
      let text = try await textNetwork(hidden, capacity: capacity, activePositions: ids.count)
      timing?("text", ProcessInfo.processInfo.systemUptime - start)
      start = ProcessInfo.processInfo.systemUptime
      var classes: [Int] = []
      for first in stride(from: 0, to: timestampPositions.count, by: bundle.headCapacity) {
        let count = min(bundle.headCapacity, timestampPositions.count - first)
        var selected = GraniteTileTensor(1024, bundle.headCapacity)
        for i in 0..<count {
          for c in 0..<1024 {
            selected.values[c * bundle.headCapacity + i] =
              text.values[c * capacity + timestampPositions[first + i]]
          }
        }
        let output = try await run("head", inputs: ["hidden": selected.array()], output: "logits")
        let logits = GraniteTileTensor(output)
        guard logits.channels == bundle.timestampClasses, logits.count == bundle.headCapacity,
          logits.values.allSatisfy(\.isFinite)
        else { throw GraniteError.nonfiniteOutput }
        for i in 0..<count {
          var best = 0
          for c in 1..<bundle.timestampClasses
          where logits.values[c * logits.count + i] > logits.values[best * logits.count + i] {
            best = c
          }
          classes.append(best)
        }
      }
      let milliseconds = QwenAlignmentText.repairedMilliseconds(
        classes.map { $0 * bundle.timestampMilliseconds })
      let timings = words.indices.map { i in
        STTWordTiming(
          text: words[i], startSeconds: Double(milliseconds[2 * i]) / 1000,
          endSeconds: Double(milliseconds[2 * i + 1]) / 1000)
      }
      timing?("head_and_timestamps", ProcessInfo.processInfo.systemUptime - start)
      return QwenAlignmentResult(
        words: timings, timestampClasses: classes, inputTokenIDs: ids,
        audioPositions: features.audioPositions, textCapacity: capacity)
    }

    private func encode(_ features: QwenAlignmentFeatures.Output) async throws -> GraniteTileTensor
    {
      let start = ProcessInfo.processInfo.systemUptime
      var projected = GraniteTileTensor(1024, features.audioPositions)
      let melWindows = features.paddedFrames / 100
      for first in stride(from: 0, to: melWindows, by: bundle.cnnBatch) {
        try Task.checkCancellation()
        var input = [Float16](repeating: 0, count: bundle.cnnBatch * 128 * 100)
        for b in 0..<min(bundle.cnnBatch, melWindows - first) {
          for c in 0..<128 {
            for t in 0..<100 {
              input[(b * 128 + c) * 100 + t] = Float16(
                features.values[c * features.paddedFrames + (first + b) * 100 + t])
            }
          }
        }
        let packed = GraniteTileTensor(input, 128, bundle.cnnBatch * 100).array(shape: [
          bundle.cnnBatch, 1, 128, 100,
        ])
        let output = try await run("subsampling", inputs: ["mel": packed])
        let tile = GraniteTileTensor(output)
        projected.copy(
          tile, to: first * 13, count: min(tile.count, features.audioPositions - first * 13))
      }
      timing?("subsampling", ProcessInfo.processInfo.systemUptime - start)
      try diagnostic?("audio_input", projected.values.map(Float.init))
      let encoderStart = ProcessInfo.processInfo.systemUptime
      var encoded = GraniteTileTensor(1024, features.audioPositions)
      for first in stride(from: 0, to: features.audioPositions, by: 104) {
        try Task.checkCancellation()
        let count = min(104, features.audioPositions - first)
        var valid = GraniteTileTensor(1, bundle.audioCapacity)
        for i in 0..<count { valid.values[i] = 1 }
        let output = try await run(
          "audio",
          inputs: [
            "hidden": projected.arrayTile(first, bundle.audioCapacity), "valid": valid.array(),
          ])
        encoded.copy(GraniteTileTensor(output), to: first, count: count)
      }
      timing?("audio_encoder", ProcessInfo.processInfo.systemUptime - encoderStart)
      try diagnostic?("audio_output", encoded.values.map(Float.init))
      guard encoded.values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
      return encoded
    }

    private func run(_ name: String, inputs: [String: NDArray], output: String = "hidden")
      async throws -> NDArray
    {
      guard let function = functions[name + "/main"] else { throw GraniteError.missingOutput(name) }
      let interval = signposter.beginInterval(
        "Qwen graph", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
      defer { signposter.endInterval("Qwen graph", interval) }
      var result = try await function.run(inputs: inputs)
      guard let tensor = result.remove(output)?.ndArray else {
        throw GraniteError.missingOutput(output)
      }
      return tensor
    }

    private func textNetwork(_ initial: GraniteTileTensor, capacity: Int, activePositions: Int)
      async throws -> GraniteTileTensor
    {
      if !bundle.textCapacities.contains(capacity) {
        return try await cachedTextNetwork(initial, activePositions: activePositions)
      }
      var cosine = GraniteTileTensor(128, capacity)
      var sine = cosine
      for c in 0..<128 {
        for t in 0..<capacity {
          // The source computes rotary phases in FP32 before casting to FP16.
          let inverse = Float(1 / pow(bundle.ropeTheta, Double(2 * (c % 64)) / 128))
          let angle = Float(t) * inverse
          cosine.values[c * capacity + t] = Float16(cosf(angle))
          sine.values[c * capacity + t] = Float16(sinf(angle))
        }
      }
      var mask = GraniteTileTensor(capacity, capacity)
      for key in 0..<capacity {
        for query in 0..<key { mask.values[key * capacity + query] = -40000 }
      }
      let cos = InferenceFunction.AsyncValue(cosine.array())
      let sin = InferenceFunction.AsyncValue(sine.array())
      let causal = InferenceFunction.AsyncValue(mask.array())
      var hidden = InferenceFunction.AsyncValue(initial.array())
      let stream = ComputeStream()
      var last: [InferenceFunction.AsyncValue] = []
      do {
        for stage in 0..<(bundle.stageBoundaries.count - 1) {
          try Task.checkCancellation()
          let interval = signposter.beginInterval(
            "Qwen graph", id: signposter.makeSignpostID(), "text_\(stage, privacy: .public)")
          defer { signposter.endInterval("Qwen graph", interval) }
          guard let function = functions["text_\(stage)/positions_\(capacity)"] else {
            throw GraniteError.missingOutput("Qwen text stage")
          }
          let outputs = try function.encode(
            inputs: ["hidden": hidden, "cos": cos, "sin": sin, "mask": causal], to: stream)
          last = Array(outputs.values)
          guard let next = outputs["hidden"] else {
            throw GraniteError.missingOutput("Qwen text hidden")
          }
          hidden = next
          // Bound retained intermediate buffers while avoiding a host copy.
          guard let array = try await hidden.ndArray else {
            throw GraniteError.missingOutput("Qwen text tensor")
          }
          if let diagnostic {
            try diagnostic("text_\(stage)_output", GraniteTileTensor(array).values.map(Float.init))
          }
          hidden = InferenceFunction.AsyncValue(array)
        }
        guard let array = try await hidden.ndArray else {
          throw GraniteError.missingOutput("Qwen text output")
        }
        let result = GraniteTileTensor(array)
        guard result.values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
        return result
      } catch {
        for value in last { _ = try? await value.ndArray }
        throw error
      }
    }

    private func cachedTextNetwork(_ initial: GraniteTileTensor, activePositions: Int) async throws
      -> GraniteTileTensor
    {
      let width = bundle.prefillCapacity
      let history = bundle.contextCapacity - width
      let stages = bundle.stageBoundaries.count - 1
      let initialization = ProcessInfo.processInfo.systemUptime
      func zeroCache(_ layers: Int) -> NDArray {
        var array = NDArray(shape: [layers, 1024, 1, history], scalarType: .float16)
        let view = array.mutableView(as: Float16.self)
        view.withUnsafeMutablePointer { pointer, shape, strides in
          let layerStride = strides[0]
          let channelStride = strides[1]
          let positionStride = strides[3]
          for layer in 0..<shape[0] {
            for channel in 0..<1024 {
              let row = pointer.advanced(by: layer * layerStride + channel * channelStride)
              if positionStride == 1 {
                row.update(repeating: 0, count: history)
              } else {
                for t in 0..<history { row[t * positionStride] = 0 }
              }
            }
          }
        }
        return array
      }
      var keys = (0..<stages).map {
        zeroCache(bundle.stageBoundaries[$0 + 1] - bundle.stageBoundaries[$0])
      }
      var values = (0..<stages).map {
        zeroCache(bundle.stageBoundaries[$0 + 1] - bundle.stageBoundaries[$0])
      }
      timing?("cache_initialize", ProcessInfo.processInfo.systemUptime - initialization)
      var graphSeconds = 0.0
      var copySeconds = 0.0
      var result = GraniteTileTensor(1024, initial.count)
      for first in stride(from: 0, to: activePositions, by: width) {
        try Task.checkCancellation()
        var cosine = GraniteTileTensor(128, width)
        var sine = cosine
        for c in 0..<128 {
          for t in 0..<width {
            let inverse = Float(1 / pow(bundle.ropeTheta, Double(2 * (c % 64)) / 128))
            let angle = Float(first + t) * inverse
            cosine.values[c * width + t] = Float16(cosf(angle))
            sine.values[c * width + t] = Float16(sinf(angle))
          }
        }
        var mask = GraniteTileTensor(bundle.contextCapacity, width)
        mask.values = .init(repeating: -40000, count: bundle.contextCapacity * width)
        for key in 0..<first { for query in 0..<width { mask.values[key * width + query] = 0 } }
        for key in 0..<width {
          for query in key..<width { mask.values[(history + key) * width + query] = 0 }
        }
        let cos = cosine.array()
        let sin = sine.array()
        let causal = mask.array()
        var hidden = initial.arrayTile(first, width)
        for stage in 0..<stages {
          try Task.checkCancellation()
          guard let function = functions["text_\(stage)/prefill_\(width)"] else {
            throw GraniteError.missingOutput("Qwen causal prefill")
          }
          let interval = signposter.beginInterval(
            "Qwen graph", id: signposter.makeSignpostID(), "prefill_\(stage, privacy: .public)")
          defer { signposter.endInterval("Qwen graph", interval) }
          let graphStart = ProcessInfo.processInfo.systemUptime
          var output = try await function.run(inputs: [
            "hidden": hidden, "cos": cos, "sin": sin, "mask": causal,
            "keys": keys[stage], "values": values[stage],
          ])
          graphSeconds += ProcessInfo.processInfo.systemUptime - graphStart
          guard let next = output.remove("hidden")?.ndArray, let k = output.remove("keys")?.ndArray,
            let v = output.remove("values")?.ndArray
          else { throw GraniteError.missingOutput("Qwen prefill outputs") }
          hidden = next
          if first < history {
            let copyStart = ProcessInfo.processInfo.systemUptime
            Self.appendCache(k, to: &keys[stage], at: first, count: min(width, history - first))
            Self.appendCache(v, to: &values[stage], at: first, count: min(width, history - first))
            copySeconds += ProcessInfo.processInfo.systemUptime - copyStart
          }
        }
        result.copy(
          GraniteTileTensor(hidden), to: first, count: min(width, activePositions - first))
      }
      timing?("prefill_graphs", graphSeconds)
      timing?("cache_append", copySeconds)
      guard result.values.allSatisfy(\.isFinite) else { throw GraniteError.nonfiniteOutput }
      return result
    }

    private static func appendCache(
      _ block: NDArray, to cache: inout NDArray, at first: Int, count: Int
    ) {
      block.view(as: Float16.self).withUnsafePointer { source, shape, sourceStrides in
        let target = cache.mutableView(as: Float16.self)
        target.withUnsafeMutablePointer { destination, _, strides in
          let targetLayer = strides[0]
          let targetChannel = strides[1]
          let targetPosition = strides[3]
          let sourceLayer = sourceStrides[0]
          let sourceChannel = sourceStrides[1]
          let sourcePosition = sourceStrides[3]
          for layer in 0..<shape[0] {
            for channel in 0..<shape[1] {
              let from = source.advanced(by: layer * sourceLayer + channel * sourceChannel)
              let to = destination.advanced(
                by: layer * targetLayer + channel * targetChannel + first * targetPosition)
              if sourcePosition == 1 && targetPosition == 1 {
                to.update(from: from, count: count)
              } else {
                for t in 0..<count { to[t * targetPosition] = from[t * sourcePosition] }
              }
            }
          }
        }
      }
    }
  }
#endif
