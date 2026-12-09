import Darwin
import Foundation

#if canImport(CoreAI)
  import CoreAI
  import STTAccelerate
  import os

  public struct PocketSynthesis: Sendable {
    public let pcm: [Float]
    public let latentFrames: Int
    public var audioSeconds: Double { Double(pcm.count) / 24000 }
  }

  /// Pocket's checkpoint-selected one-step sampler and stateful Mimi audio decoder.
  public actor PocketSynthesizer: TTSGenerationReporting, TTSSynthesizing, TTSLanguageResolving {
    public private(set) var generationStatistics = TTSGenerationStatistics()
    public private(set) var bundle: PocketModelBundle
    private var tokenizer: PocketTokenizer
    private var embeddings: [Float16], projection: [Float], bos: [Float]
    private var voiceKeys, voiceValues: [Float16]
    private var activeVoice: String
    private struct ReferenceConditioning {
      let keys, values: [Float16]
      let positions: Int
    }
    private var referenceVoice: TTSVoiceReference?
    private var referenceConditioning: ReferenceConditioning?
    private var useReferenceVoice: Bool
    private var voicePrefixPositions: Int {
      if useReferenceVoice, let referenceConditioning { return referenceConditioning.positions }
      return bundle.voicePrefixes[activeVoice]!
    }
    private var selectedVoiceKeys: [Float16] {
      useReferenceVoice ? (referenceConditioning?.keys ?? voiceKeys) : voiceKeys
    }
    private var selectedVoiceValues: [Float16] {
      useReferenceVoice ? (referenceConditioning?.values ?? voiceValues) : voiceValues
    }
    private let policy: GladeComputePolicy
    private let codecBatchSize: Int
    private let timing: (@Sendable (String, Double) -> Void)?
    private var functions: [String: InferenceFunction] = [:]
    private var fullCodecMasks: [Int: NDArray] = [:]
    private var busy = false
    private let signposter = OSSignposter(subsystem: "Glade", category: "Pocket")

    public init(
      bundle: PocketModelBundle, computePolicy: GladeComputePolicy = .automatic,
      codecBatchSize: Int = 8, language: String? = nil, voice: String? = nil,
      referenceVoice: TTSVoiceReference? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      guard referenceVoice == nil || voice == nil else {
        throw TTSError.invalidRequest(
          "Choose either a Pocket preset voice or an audio reference, not both.")
      }
      let selection = try bundle.selection(language: language, voice: voice)
      let bundle = try bundle.selecting(selection.language)
      self.bundle = bundle
      activeVoice = selection.voice
      self.referenceVoice = referenceVoice
      useReferenceVoice = referenceVoice != nil && voice == nil
      policy = computePolicy
      timing = stageTiming
      guard bundle.codecBatches.contains(codecBatchSize) else {
        throw PocketError.invalidBundle("unsupported codec batch")
      }
      self.codecBatchSize = codecBatchSize
      let resources = try Self.resources(bundle: bundle, voice: selection.voice)
      tokenizer = resources.tokenizer
      embeddings = resources.embeddings
      projection = resources.projection
      bos = resources.bos
      voiceKeys = resources.keys
      voiceValues = resources.values
    }
    private struct Resources {
      let tokenizer: PocketTokenizer
      let embeddings, keys, values: [Float16]
      let projection, bos: [Float]
    }
    private static func resources(bundle: PocketModelBundle, voice: String) throws -> Resources {
      func load<T>(_ name: String, _ type: T.Type, count: Int) throws -> [T] {
        let data = try Data(contentsOf: bundle.directory.appending(path: name))
        guard data.count == count * MemoryLayout<T>.stride else {
          throw PocketError.invalidBundle("invalid resource \(name)")
        }
        return data.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
      }
      let m = bundle.architecture
      let count = m.layers * m.kv_heads * bundle.voicePrefixes[voice]! * m.head_dimension
      return Resources(
        tokenizer: try PocketTokenizer(
          data: Data(contentsOf: bundle.directory.appending(path: "tokenizer.json"))),
        embeddings: try load(
          "embeddings.f16", Float16.self, count: m.vocabulary_size * m.hidden_size),
        keys: try load(voice + "-keys.f16", Float16.self, count: count),
        values: try load(voice + "-values.f16", Float16.self, count: count),
        projection: try load(
          "input-projection.f32", Float.self, count: m.hidden_size * m.latent_dimension),
        bos: try load("bos.f32", Float.self, count: m.latent_dimension))
    }
    private func selection(language: String?, voice: String?) throws -> (
      language: PocketModelBundle.Language, voice: String
    ) {
      let effectiveVoice = voice ?? (language == nil ? activeVoice : nil)
      let effectiveLanguage =
        language
        ?? (effectiveVoice.map { bundle.voices.contains($0) } == true ? bundle.language : nil)
      return try bundle.selection(language: effectiveLanguage, voice: effectiveVoice)
    }
    private func select(language: String?, voice: String?) throws {
      let selection = try selection(language: language, voice: voice)
      useReferenceVoice = referenceVoice != nil && voice == nil
      guard selection.language.id != bundle.language || selection.voice != activeVoice else {
        return
      }
      let next = try bundle.selecting(selection.language)
      let resources = try Self.resources(bundle: next, voice: selection.voice)
      if next.language != bundle.language {
        referenceConditioning = nil
        functions.removeAll()
        fullCodecMasks.removeAll()
      }
      bundle = next
      activeVoice = selection.voice
      tokenizer = resources.tokenizer
      embeddings = resources.embeddings
      projection = resources.projection
      bos = resources.bos
      voiceKeys = resources.keys
      voiceValues = resources.values
    }
    func requestLanguage(_ request: TTSRequest) throws -> String {
      try selection(language: request.language, voice: request.voice).language.id
    }
    /// Resolve against the current selection without changing later requests' defaults.
    func plannedRequest(_ request: TTSRequest) throws -> TTSRequest {
      let selection = try selection(language: request.language, voice: request.voice)
      var result = request
      result.language = selection.language.id
      result.voice = referenceVoice != nil && request.voice == nil ? nil : selection.voice
      return result
    }
    func textChunks(_ text: String, language: String? = nil, voice: String? = nil) throws
      -> [String]
    {
      guard !busy else { throw PocketError.busy }
      let selection = try selection(language: language, voice: voice)
      let selected = try bundle.selecting(selection.language)
      let selectedTokenizer: PocketTokenizer
      if selected.language == bundle.language {
        selectedTokenizer = tokenizer
      } else {
        selectedTokenizer = try PocketTokenizer(
          data: Data(contentsOf: selected.directory.appending(path: "tokenizer.json")))
      }
      return try PocketText.chunks(
        text, tokenizer: selectedTokenizer, configuration: selected.preprocessing)
    }

    public func prepare() async throws {
      guard !busy else { throw PocketError.busy }
      busy = true
      defer { busy = false }
      try await load()
      try await prepareReferenceVoice()
    }
    /// Releases executable graphs while retaining the bounded, encoded voice prefix.
    public func unload() async throws {
      guard !busy else { throw PocketError.busy }
      functions.removeAll()
      fullCodecMasks.removeAll()
    }
    private func load() async throws {
      for name in ["language", "codec"]
      where functions[name + "/" + (name == "codec" ? "main" : "decode")] == nil {
        let options: SpecializationOptions
        switch policy {
        case .cpu: options = .cpuOnly
        case .gpu: options = .init(preferredComputeUnitKind: .gpu)
        case .automatic:
          switch bundle.computeUnits[name] {
          case "cpu": options = .cpuOnly
          case "neural_engine": options = .init(preferredComputeUnitKind: .neuralEngine)
          default: options = .init(preferredComputeUnitKind: .gpu)
          }
        }
        let begin = ProcessInfo.processInfo.systemUptime
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
          options: options,
          names: name == "codec"
            ? bundle.codecBatches.map { $0 == 1 ? "main" : "batch_\($0)" } : ["prefill", "decode"],
          onRetry: { _ in })
        for (entry, function) in loaded { functions[name + "/" + entry] = function }
        timing?("prepare_" + name, ProcessInfo.processInfo.systemUptime - begin)
      }
    }

    public func synthesize(
      text: String, language: String? = nil, voice: String? = nil, seed: UInt64 = 42,
      audioChunk: (@Sendable ([Float]) async throws -> Void)? = nil
    ) async throws -> PocketSynthesis {
      guard !busy else { throw PocketError.busy }
      busy = true
      defer { busy = false }
      try select(language: language, voice: voice)
      try await load()
      try await prepareReferenceVoice()
      let chunks = try PocketText.chunks(
        text, tokenizer: tokenizer, configuration: bundle.preprocessing)
      var pcm = [Float]()
      var frames = 0
      var rng = PocketNoise(seed: seed)
      let m = bundle.architecture
      for text in chunks {
        let prepared = try PocketText.prepare(text, configuration: bundle.preprocessing)
        let ids = tokenizer.encode(prepared.text)
        let maximumFrames = Int(
          ceil(
            (Double(ids.count) / m.tokens_per_second_estimate + m.generation_seconds_padding) * 12.5
          ))
        guard !ids.isEmpty,
          voicePrefixPositions + ids.count + maximumFrames <= bundle.contextCapacity
        else {
          throw PocketError.invalidBundle(
            "utterance exceeds the full-history cache; supply sentence-sized text")
        }
        var keys = cache(
          layers: m.layers, heads: m.kv_heads, capacity: bundle.contextCapacity,
          prefix: selectedVoiceKeys)
        var values = cache(
          layers: m.layers, heads: m.kv_heads, capacity: bundle.contextCapacity,
          prefix: selectedVoiceValues
        )
        var offset = voicePrefixPositions
        for start in stride(from: 0, to: ids.count, by: bundle.prefillPositions) {
          let count = min(bundle.prefillPositions, ids.count - start)
          let q = bundle.prefillPositions
          var hidden = [Float16](repeating: 0, count: m.hidden_size * q)
          for i in 0..<count {
            for c in 0..<m.hidden_size {
              hidden[c * q + i] = embeddings[ids[start + i] * m.hidden_size + c]
            }
          }
          let rotary = Self.rotary(q, offset: offset)
          let result = try await run(
            "language/prefill",
            inputs: [
              "hidden": Self.array(hidden, [1, m.hidden_size, 1, q]),
              "cos": rotary.0, "sin": rotary.1,
              "mask": Self.mask(q, past: offset, capacity: bundle.contextCapacity),
              "keys": keys, "values": values, "noise": Self.zeros([1, m.latent_dimension, 1, q]),
            ])
          updateCache(try output(result, "next_keys"), to: &keys, at: offset, count: count)
          updateCache(try output(result, "next_values"), to: &values, at: offset, count: count)
          offset += count
        }
        var codec = CodecState(
          keys: Self.zeros([
            m.codec_layers, m.codec_heads, m.codec_context_capacity, m.codec_head_dimension,
          ]),
          values: Self.zeros([
            m.codec_layers, m.codec_heads, m.codec_context_capacity, m.codec_head_dimension,
          ]),
          convolution: Self.zeros([1, bundle.codecStateCount, 1, 1]))
        var latent = bos
        var eosStep: Int?
        var completed = false
        var pending = [[Float]]()
        for step in 0..<maximumFrames {
          try Task.checkCancellation()
          var hidden = [Float](repeating: 0, count: m.hidden_size)
          stt_sgemv(
            false, Int32(m.hidden_size), Int32(m.latent_dimension), 1, projection,
            Int32(m.latent_dimension), latent, 1, 0, &hidden, 1)
          let rotary = Self.rotary(1, offset: offset)
          let result = try await run(
            "language/decode",
            inputs: [
              "hidden": Self.array(hidden.map(Float16.init), [1, m.hidden_size, 1, 1]),
              "cos": rotary.0, "sin": rotary.1,
              "mask": Self.mask(1, past: offset, capacity: bundle.contextCapacity),
              "keys": keys, "values": values,
              "noise": Self.array(
                (0..<m.latent_dimension).map { _ in
                  Float16(rng.normal() * Float(sqrt(m.temperature)))
                }, [1, m.latent_dimension, 1, 1]),
            ])
          updateCache(try output(result, "next_keys"), to: &keys, at: offset, count: 1)
          updateCache(try output(result, "next_values"), to: &values, at: offset, count: 1)
          offset += 1
          latent = try Self.floats(output(result, "latent"))
          if try Self.floats(output(result, "eos"))[0] > Float(m.eos_threshold), eosStep == nil,
            step >= m.minimum_frames_before_eos
          {
            eosStep = step
          }
          if let eosStep,
            step >= eosStep + (m.model_recommended_frames_after_eos ?? prepared.framesAfterEOS)
          {
            completed = true
            break
          }
          pending.append(latent)
          if pending.count == codecBatchSize {
            let decoded = try await decodeCodec(pending, state: consume codec)
            codec = decoded.state
            try await audioChunk?(decoded.pcm)
            pcm.append(contentsOf: decoded.pcm)
            frames += pending.count
            pending.removeAll(keepingCapacity: true)
          }
        }
        TTSGenerationLog.attempt(
          completed: completed, model: "pocketTTS", statistics: &generationStatistics)
        guard completed else { throw PocketError.generationLimit }
        while !pending.isEmpty {
          let count = bundle.codecBatches.filter { $0 <= pending.count && $0 <= codecBatchSize }
            .max()!
          let decoded = try await decodeCodec(Array(pending.prefix(count)), state: consume codec)
          codec = decoded.state
          try await audioChunk?(decoded.pcm)
          pcm.append(contentsOf: decoded.pcm)
          frames += count
          pending.removeFirst(count)
        }
      }
      return PocketSynthesis(pcm: pcm, latentFrames: frames)
    }

    /// Encode a new audio reference once; subsequent requests reuse its model-specific KV prefix.
    /// A named voice on an individual request overrides the reference for that request.
    public func setReferenceVoice(_ reference: TTSVoiceReference?) async throws {
      guard !busy else { throw PocketError.busy }
      busy = true
      defer { busy = false }
      let previous = (referenceVoice, referenceConditioning, useReferenceVoice)
      referenceVoice = reference
      referenceConditioning = nil
      useReferenceVoice = reference != nil
      do {
        if reference != nil {
          try await load()
          try await prepareReferenceVoice()
        }
      } catch {
        (referenceVoice, referenceConditioning, useReferenceVoice) = previous
        throw error
      }
    }

    private func prepareReferenceVoice() async throws {
      guard useReferenceVoice, referenceConditioning == nil, let referenceVoice else { return }
      let reader = try STTAudioFileReader(url: referenceVoice.audioURL, sampleRate: 24000)
      guard reader.duration.isFinite, reader.duration > 0, reader.duration <= 30 else {
        throw TTSError.invalidRequest(
          "Pocket voice references must contain up to 30 seconds of audio.")
      }
      var raw = [Float]()
      while let part = try reader.read(seconds: 5) {
        raw.append(contentsOf: part)
        guard raw.count <= 30 * 24000 else {
          throw TTSError.invalidRequest(
            "Pocket voice references must contain up to 30 seconds of audio.")
        }
      }
      let pcm = try PocketVoicePrompt.endingOnPause(raw)
      let m = bundle.architecture
      let e = m.voice_encoder
      let latentCount = (pcm.count + m.samples_per_latent - 1) / m.samples_per_latent
      let prefix = latentCount + (e.insert_bos ? 1 : 0)
      guard prefix < bundle.contextCapacity else {
        throw TTSError.invalidRequest(
          "The voice reference exceeds this Pocket bundle's context capacity.")
      }
      let options: SpecializationOptions
      switch policy {
      case .cpu: options = .cpuOnly
      case .gpu: options = .init(preferredComputeUnitKind: .gpu)
      case .automatic:
        switch bundle.computeUnits["voice_encoder"] {
        case "cpu": options = .cpuOnly
        case "gpu": options = .init(preferredComputeUnitKind: .gpu)
        default: options = .init(preferredComputeUnitKind: .neuralEngine)
        }
      }
      let loaded = try await CoreAIModelAsset.loadFunctions(
        asset: CoreAIModelAsset.required(in: bundle.directory, named: "voice_encoder"),
        options: options, names: ["main"], onRetry: { _ in })
      functions["voice_encoder/main"] = loaded["main"]
      defer { functions.removeValue(forKey: "voice_encoder/main") }
      var encoderKeys = Self.zeros([e.layers, e.heads, e.context_capacity, e.head_dimension])
      var encoderValues = Self.zeros([e.layers, e.heads, e.context_capacity, e.head_dimension])
      var convolution = Self.zeros([1, bundle.voiceEncoderStateCount, 1, 1])
      var conditioning = [Float16]()
      // Frame-major so the speaker projection's output can feed normal language prefill.
      if e.insert_bos {
        let data = try Data(contentsOf: bundle.directory.appending(path: "voice-bos.f16"))
        guard data.count == m.hidden_size * 2 else {
          throw PocketError.invalidBundle("invalid voice BOS")
        }
        conditioning = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
      }
      var past = 0
      var offset = 0
      for start in stride(from: 0, to: pcm.count, by: e.samples_per_call) {
        try Task.checkCancellation()
        let available = min(e.samples_per_call, pcm.count - start)
        var block = pcm[start..<(start + available)].map(Float16.init)
        block.append(contentsOf: repeatElement(0, count: e.samples_per_call - available))
        let rotary = Self.rotary(e.positions_per_call, offset: offset, dimension: e.head_dimension)
        let result = try await run(
          "voice_encoder/main",
          inputs: [
            "pcm": Self.array(block, [1, 1, 1, e.samples_per_call]), "cos": rotary.0,
            "sin": rotary.1,
            "mask": Self.mask(
              e.positions_per_call, past: past, capacity: e.context_capacity,
              context: e.attention_context),
            "keys": encoderKeys, "values": encoderValues, "state": convolution,
            "first": Self.array([offset == 0 ? 1 : 0], [1, 1, 1, 1]),
          ])
        Self.advance(
          try output(result, "next_keys"), cache: &encoderKeys, past: past,
          count: e.positions_per_call)
        Self.advance(
          try output(result, "next_values"), cache: &encoderValues, past: past,
          count: e.positions_per_call)
        convolution = try output(result, "next_state")
        past = min(e.context_capacity, past + e.positions_per_call)
        offset += e.positions_per_call
        let values = try Self.floats(output(result, "conditioning"))
        let valid = (available + m.samples_per_latent - 1) / m.samples_per_latent
        guard values.count == m.hidden_size * e.latents_per_call, values.allSatisfy(\.isFinite)
        else {
          throw PocketError.invalidBundle("invalid voice encoder output")
        }
        for position in 0..<valid {
          for channel in 0..<m.hidden_size {
            conditioning.append(Float16(values[channel * e.latents_per_call + position]))
          }
        }
      }
      var keys = Self.zeros([m.layers, m.kv_heads, bundle.contextCapacity, m.head_dimension])
      var values = Self.zeros([m.layers, m.kv_heads, bundle.contextCapacity, m.head_dimension])
      for start in stride(from: 0, to: prefix, by: bundle.prefillPositions) {
        try Task.checkCancellation()
        let count = min(bundle.prefillPositions, prefix - start)
        let q = bundle.prefillPositions
        var hidden = [Float16](repeating: 0, count: m.hidden_size * q)
        for position in 0..<count {
          for channel in 0..<m.hidden_size {
            hidden[channel * q + position] =
              conditioning[(start + position) * m.hidden_size + channel]
          }
        }
        let rotary = Self.rotary(q, offset: start)
        let result = try await run(
          "language/prefill",
          inputs: [
            "hidden": Self.array(hidden, [1, m.hidden_size, 1, q]), "cos": rotary.0,
            "sin": rotary.1,
            "mask": Self.mask(q, past: start, capacity: bundle.contextCapacity),
            "keys": keys, "values": values, "noise": Self.zeros([1, m.latent_dimension, 1, q]),
          ])
        Self.append(try output(result, "next_keys"), to: &keys, at: start, count: count)
        Self.append(try output(result, "next_values"), to: &values, at: start, count: count)
      }
      func compact(_ array: NDArray) -> [Float16] {
        array.view(as: Float16.self).withUnsafePointer { data, shape, strides in
          var result = [Float16]()
          result.reserveCapacity(m.layers * m.kv_heads * prefix * m.head_dimension)
          for layer in 0..<shape[0] {
            for head in 0..<shape[1] {
              for position in 0..<prefix {
                for dimension in 0..<shape[3] {
                  result.append(
                    data[
                      layer * strides[0] + head * strides[1] + position * strides[2] + dimension
                        * strides[3]])
                }
              }
            }
          }
          return result
        }
      }
      referenceConditioning = ReferenceConditioning(
        keys: compact(keys), values: compact(values), positions: prefix)
    }

    private struct CodecState: Sendable {
      var keys, values, convolution: NDArray
      var past = 0, offset = 0
    }
    private func decodeCodec(_ batch: [[Float]], state: consuming CodecState) async throws -> (
      state: CodecState, pcm: [Float]
    ) {
      var next = consume state
      let past = next.past
      let offset = next.offset
      let count = batch.count
      let m = bundle.architecture
      let positions = count * m.codec_positions
      var input = [Float16](repeating: 0, count: count * m.latent_dimension)
      for c in 0..<m.latent_dimension {
        for i in 0..<count { input[c * count + i] = Float16(batch[i][c]) }
      }
      let r = Self.rotary(positions, offset: offset, dimension: m.codec_head_dimension)
      let mask: NDArray
      if past == m.codec_context_capacity {
        if let cached = fullCodecMasks[positions] {
          mask = cached
        } else {
          mask = Self.mask(
            positions, past: past, capacity: m.codec_context_capacity,
            context: m.codec_attention_context)
          fullCodecMasks[positions] = mask
        }
      } else {
        mask = Self.mask(
          positions, past: past, capacity: m.codec_context_capacity,
          context: m.codec_attention_context)
      }
      let audio = try await run(
        "codec/" + (count == 1 ? "main" : "batch_\(count)"),
        inputs: [
          "latent": Self.array(input, [1, m.latent_dimension, 1, count]), "cos": r.0, "sin": r.1,
          "mask": mask, "keys": next.keys, "values": next.values, "state": next.convolution,
        ])
      let updateBegin = ProcessInfo.processInfo.systemUptime
      Self.advance(try output(audio, "next_keys"), cache: &next.keys, past: past, count: positions)
      Self.advance(
        try output(audio, "next_values"), cache: &next.values, past: past, count: positions)
      next.past = min(m.codec_context_capacity, past + positions)
      next.offset += positions
      next.convolution = try output(audio, "next_state")
      timing?("host/codec_state", ProcessInfo.processInfo.systemUptime - updateBegin)
      var values = try Self.floats(output(audio, "pcm"))
      guard values.count == count * m.samples_per_latent, values.allSatisfy(\.isFinite) else {
        throw PocketError.invalidBundle("invalid codec output")
      }
      if offset == 0 { for i in 0..<120 { values[i] *= Float(i) / 119 } }
      return (next, values)
    }

    private func run(_ name: String, inputs: [String: NDArray]) async throws -> [String: NDArray] {
      let begin = ProcessInfo.processInfo.systemUptime
      let id = signposter.beginInterval(
        "Pocket graph", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
      defer { signposter.endInterval("Pocket graph", id) }
      guard let function = functions[name] else {
        throw PocketError.invalidBundle("missing function \(name)")
      }
      var result = try await function.run(inputs: inputs)
      timing?(name, ProcessInfo.processInfo.systemUptime - begin)
      var arrays = [String: NDArray]()
      let keys =
        name.hasPrefix("voice_encoder/")
        ? ["conditioning", "next_keys", "next_values", "next_state"]
        : name.hasPrefix("codec/")
          ? ["pcm", "next_keys", "next_values", "next_state"]
          : [
            name == "language/prefill" ? "condition" : "latent", "eos", "next_keys", "next_values",
          ]
      for key in keys {
        guard let array = result.remove(key)?.ndArray else {
          throw PocketError.invalidBundle("missing output \(key)")
        }
        guard array.scalarType == .float16 else {
          throw PocketError.invalidBundle("invalid scalar type for \(name)/\(key)")
        }
        let m = bundle.architecture
        let expected: [Int]
        switch key {
        case "next_keys", "next_values":
          let cache = inputs["keys"]!.shape
          expected = [cache[0], cache[1], inputs["mask"]!.shape[2], cache[3]]
        case "next_state":
          let state = inputs["state"]!.shape
          expected = (0..<state.count).map { state[$0] }
        case "condition": expected = [1, m.condition_size, 1, inputs["mask"]!.shape[2]]
        case "latent": expected = [1, m.latent_dimension, 1, 1]
        case "eos": expected = [1, 1, 1, inputs["mask"]!.shape[2]]
        case "pcm": expected = [1, 1, 1, inputs["latent"]!.shape[3] * m.samples_per_latent]
        case "conditioning": expected = [1, m.hidden_size, 1, m.voice_encoder.latents_per_call]
        default: throw PocketError.invalidBundle("unknown graph output \(key)")
        }
        let shape = array.shape
        guard shape.count == expected.count,
          (0..<shape.count).allSatisfy({ shape[$0] == expected[$0] })
        else {
          throw PocketError.invalidBundle("invalid output geometry \(name)/\(key)")
        }
        arrays[key] = array
      }
      return arrays
    }
    private func output(_ result: [String: NDArray], _ key: String) throws -> NDArray {
      guard let value = result[key] else {
        throw PocketError.invalidBundle("missing output \(key)")
      }
      return value
    }
    private static func array(_ values: [Float16], _ shape: [Int]) -> NDArray {
      var result = NDArray(shape: shape, scalarType: .float16)
      var view = result.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return result
    }
    private static func zeros(_ shape: [Int]) -> NDArray {
      array([Float16](repeating: 0, count: shape.reduce(1, *)), shape)
    }
    private static func floats(_ array: NDArray) throws -> [Float] {
      return array.view(as: Float16.self).withUnsafePointer { p, shape, s in
        var values = [Float]()
        values.reserveCapacity(shape[0] * shape[1] * shape[2] * shape[3])
        for b in 0..<shape[0] {
          for c in 0..<shape[1] {
            for h in 0..<shape[2] {
              for w in 0..<shape[3] {
                values.append(Float(p[b * s[0] + c * s[1] + h * s[2] + w * s[3]]))
              }
            }
          }
        }
        return values
      }
    }
    private func cache(layers: Int, heads: Int, capacity: Int, prefix: [Float16]) -> NDArray {
      var result = Self.zeros([layers, heads, capacity, 64])
      let source = Self.array(prefix, [layers, heads, voicePrefixPositions, 64])
      Self.append(source, to: &result, at: 0, count: voicePrefixPositions)
      return result
    }
    private func updateCache(
      _ source: NDArray, to target: inout NDArray, at position: Int, count: Int
    ) {
      guard let timing else {
        Self.append(source, to: &target, at: position, count: count)
        return
      }
      let begin = ProcessInfo.processInfo.systemUptime
      let before = target.view(as: Float16.self).withUnsafePointer { p, _, _ in UInt(bitPattern: p)
      }
      Self.append(source, to: &target, at: position, count: count)
      let after = target.view(as: Float16.self).withUnsafePointer { p, _, _ in UInt(bitPattern: p) }
      timing(
        before == after ? "host/cache_append_in_place" : "host/cache_append_reallocated",
        ProcessInfo.processInfo.systemUptime - begin)
    }
    static func append(
      _ source: NDArray, to target: inout NDArray, at position: Int, count: Int
    ) {
      source.view(as: Float16.self).withUnsafePointer { src, shape, ss in
        target.mutableView(as: Float16.self).withUnsafeMutablePointer { dst, _, ds in
          for l in 0..<shape[0] {
            for h in 0..<shape[1] {
              for t in 0..<count {
                let destination = dst + l * ds[0] + h * ds[1] + (position + t) * ds[2]
                let source = src + l * ss[0] + h * ss[1] + t * ss[2]
                if ds[3] == 1, ss[3] == 1 {
                  destination.update(from: source, count: shape[3])
                } else {
                  for d in 0..<shape[3] { destination[d * ds[3]] = source[d * ss[3]] }
                }
              }
            }
          }
        }
      }
    }
    static func advance(_ source: NDArray, cache: inout NDArray, past: Int, count: Int) {
      let capacity = cache.shape[2]
      let dimension = cache.shape[3]
      let overflow = max(0, past + count - capacity)
      if overflow > 0 {
        cache.mutableView(as: Float16.self).withUnsafeMutablePointer { p, shape, s in
          for l in 0..<shape[0] {
            for h in 0..<shape[1] {
              let start = p + l * s[0] + h * s[1]
              if s[3] == 1, s[2] == dimension {
                memmove(
                  start, start + overflow * dimension,
                  (past - overflow) * dimension * MemoryLayout<Float16>.stride)
              } else {
                for t in 0..<(past - overflow) {
                  for d in 0..<dimension {
                    start[t * s[2] + d * s[3]] = start[(t + overflow) * s[2] + d * s[3]]
                  }
                }
              }
            }
          }
        }
      }
      append(source, to: &cache, at: past - overflow, count: count)
    }
    private static func rotary(_ count: Int, offset: Int, dimension: Int = 64) -> (NDArray, NDArray)
    {
      var c = [Float16]()
      var s = [Float16]()
      for t in 0..<count {
        for d in 0..<(dimension / 2) {
          let angle = Float(t + offset) * Float(pow(10000, -Double(d) * 2 / Double(dimension)))
          c.append(Float16(cosf(angle)))
          s.append(Float16(sinf(angle)))
        }
      }
      return (array(c, [1, 1, count, dimension / 2]), array(s, [1, 1, count, dimension / 2]))
    }
    private static func mask(_ count: Int, past: Int, capacity: Int, context: Int? = nil) -> NDArray
    {
      var values = [Float16](repeating: -10000, count: count * (capacity + count))
      for q in 0..<count {
        for k in 0..<(capacity + count) {
          let position = k < capacity ? k : past + k - capacity
          let delta = past + q - position
          if k < past || k >= capacity, delta >= 0, context == nil || delta < context! {
            values[q * (capacity + count) + k] = 0
          }
        }
      }
      return array(values, [1, 1, count, capacity + count])
    }
  }

  private struct PocketNoise {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func uniform() -> Double {
      state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
      return (Double(state >> 11) + 0.5) / 9_007_199_254_740_992
    }
    mutating func normal() -> Float {
      let r = sqrt(-2 * log(uniform()))
      return Float(r * cos(2 * Double.pi * uniform()))
    }
  }
#endif
