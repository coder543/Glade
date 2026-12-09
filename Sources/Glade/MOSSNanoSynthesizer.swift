import Foundation

#if canImport(CoreAI)
  import CoreAI
  import STTAccelerate
  import os

  /// Validated Nano-codec reference codes (16 codebooks). The
  /// bundle-relative count limit is enforced by the synthesizer.
public struct MOSSNanoVoiceConditioning: Sendable {
  public let codes: [Int32]
  public init(codes: [Int32]) throws {
    guard codes.count.isMultiple(of: 16), codes.allSatisfy({ (0..<1024).contains($0) }) else {
      throw TTSError.invalidRequest("Invalid Nano reference codes")
    }
    self.codes = codes
  }
}

  /// Native Nano global/local autoregression with a causal stereo codec.
  public actor MOSSNanoSynthesizer: TTSSynthesizing, TTSGenerationReporting {
    public private(set) var generationStatistics = TTSGenerationStatistics()
    private struct Cache {
      var keys, values: NDArray
      var position = 0
    }
    private let bundle: MOSSNanoModelBundle
    private let processor: MOSSNanoTextProcessor
    private let embeddings: [Float]
    private let reference: [Int32]
    private let codec: MOSSAudioDecoder
    private let compute: MOSSCodecComputePolicy
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private let timing: (@Sendable (String, Double) -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "MOSSNano")

    public init(
      bundle: MOSSNanoModelBundle, voiceConditioning: MOSSNanoVoiceConditioning? = nil,
      computePolicy: MOSSCodecComputePolicy? = nil,
      timing: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      let referenceCodes = voiceConditioning?.codes ?? []
      guard referenceCodes.count <= bundle.metadata.maximum_reference_frames * 16
      else { throw TTSError.invalidRequest("Invalid or oversized Nano voice reference") }
      self.bundle = bundle
      reference = referenceCodes
      self.timing = timing
      compute = computePolicy ?? bundle.metadata.preferred_compute_unit_kind
      processor = MOSSNanoTextProcessor(
        tokenizer: try SentencePieceBPETokenizer(
          data: Data(contentsOf: bundle.directory.appending(path: "tokenizer.json"))))
      embeddings = try ParakeetFeatures.floats(bundle.directory.appending(path: "embeddings.f32"))
      codec = try MOSSAudioDecoder(
        directory: bundle.directory.appending(path: "codec"), computePolicy: computePolicy)
    }
    public func prepare() async throws {
      try requireIdle(&busy, TTSError.busy)
      defer { busy = false }
      try await load()
      try await codec.prepare()
    }
    public func unload() async throws {
      guard !busy else { throw TTSError.busy }
      functions.removeAll()
      try await codec.unload()
    }
    private func load() async throws {
      let unit: ComputeUnitKind = compute == .gpu ? .gpu : compute == .cpu ? .cpu : .neuralEngine
      for (name, entries) in [("global", ["prefill", "decode"]), ("local", ["main"])]
      where functions[name + "/" + entries[0]] == nil {
        let start = ProcessInfo.processInfo.systemUptime
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
          options: compute == .cpu
            ? .cpuOnly : SpecializationOptions(preferredComputeUnitKind: unit), names: entries,
          onRetry: { _ in })
        for (entry, function) in loaded { functions[name + "/" + entry] = function }
        timing?("prepare/" + name, ProcessInfo.processInfo.systemUptime - start)
      }
    }
    private func table(_ name: String, _ token: Int) -> [Float] {
      let offset = bundle.tensors[name]!.offset + token * 768
      return Array(embeddings[offset..<offset + 768])
    }
    private func embed(_ rows: [Int32], positions: Int) -> NDArray {
      let count = rows.count / 17
      var values = [Float16](repeating: 0, count: 768 * positions)
      for position in 0..<count {
        var hidden = table("transformer.wte.weight", Int(rows[position * 17]))
        for book in 0..<16 where rows[position * 17 + book + 1] != 1024 {
          let audio = table("audio_embeddings.\(book).weight", Int(rows[position * 17 + book + 1]))
          for channel in 0..<768 { hidden[channel] += audio[channel] }
        }
        for channel in 0..<768 { values[channel * positions + position] = Float16(hidden[channel]) }
      }
      return Self.array(values, [1, 768, 1, positions])
    }
    private func cache(layers: Int, capacity: Int) -> Cache {
      Cache(
        keys: Self.zeros([1, layers * 768, 1, capacity]),
        values: Self.zeros([1, layers * 768, 1, capacity]))
    }
    private func run(_ name: String, entry: String, input: NDArray, count: Int, state: inout Cache)
      async throws -> NDArray
    {
      let positions = input.shape[3]
      let capacity = state.keys.shape[3]
      let prefix = state.position
      guard count > 0, count <= positions, prefix + count <= capacity,
        let function = functions[name + "/" + entry]
      else { throw TTSError.invalidRequest("Nano context capacity exceeded") }
      var cos = [Float16](repeating: 0, count: 64 * positions)
      var sin = cos
      for channel in 0..<64 {
        for p in 0..<positions {
          let angle =
            Float(prefix + p)
            * Float(pow(bundle.metadata.rope_theta, -Double(2 * (channel % 32)) / 64))
          cos[channel * positions + p] = Float16(cosf(angle))
          sin[channel * positions + p] = Float16(sinf(angle))
        }
      }
      var mask = [Float16](repeating: -40000, count: (capacity + positions) * positions)
      for key in 0..<prefix { for query in 0..<positions { mask[key * positions + query] = 0 } }
      for key in 0..<count {
        for query in key..<positions { mask[(capacity + key) * positions + query] = 0 }
      }
      let started = ProcessInfo.processInfo.systemUptime
      let stage: StaticString =
        name == "global"
        ? (entry == "prefill" ? "GlobalPrefill" : "GlobalDecode") : "LocalDecode"
      let interval = signposter.beginInterval(stage, id: signposter.makeSignpostID())
      defer { signposter.endInterval(stage, interval) }
      var output = try await function.run(inputs: [
        "hidden": input, "cos": Self.array(cos, [1, 64, 1, positions]),
        "sin": Self.array(sin, [1, 64, 1, positions]),
        "mask": Self.array(mask, [1, capacity + positions, 1, positions]),
        "keys": state.keys, "values": state.values,
      ])
      guard let hidden = output.remove("hidden")?.ndArray,
        let keys = output.remove("next_keys")?.ndArray,
        let values = output.remove("next_values")?.ndArray
      else { throw TTSError.invalidRequest("Missing Nano transformer output") }
      Self.append(keys, to: &state.keys, position: prefix, count: count)
      Self.append(values, to: &state.values, position: prefix, count: count)
      state.position += count
      timing?(name + "/" + entry, ProcessInfo.processInfo.systemUptime - started)
      return hidden
    }
    private func prefill(_ rows: [Int32], state: inout Cache) async throws -> [Float] {
      guard rows.count.isMultiple(of: 17),
        rows.count / 17 + bundle.metadata.maximum_generated_frames
          <= bundle.metadata.context_capacity
      else {
        throw TTSError.invalidRequest("Nano text and reference exceed the context budget")
      }
      var last: [Float] = []
      for start in stride(from: 0, to: rows.count / 17, by: bundle.metadata.prefill_capacity) {
        try Task.checkCancellation()
        let count = min(bundle.metadata.prefill_capacity, rows.count / 17 - start)
        let input = embed(
          Array(rows[start * 17..<(start + count) * 17]),
          positions: bundle.metadata.prefill_capacity)
        last = Self.vector(
          try await run("global", entry: "prefill", input: input, count: count, state: &state),
          position: count - 1)
      }
      return last
    }
    private func local(_ hidden: [Float], state: inout Cache) async throws -> [Float] {
      Self.vector(
        try await run(
          "local", entry: "main", input: Self.array(hidden.map(Float16.init), [1, 768, 1, 1]),
          count: 1, state: &state), position: 0)
    }
    private func logits(_ hidden: [Float], book: Int) -> [Float] {
      var result = [Float](repeating: 0, count: 1024)
      embeddings.withUnsafeBufferPointer { weights in
        let matrix =
          weights.baseAddress! + bundle.tensors["audio_embeddings.\(book).weight"]!.offset
        stt_sgemv(false, 1024, 768, 1, matrix, 768, hidden, 1, 0, &result, 1)
      }
      return result
    }
    private func control(_ hidden: [Float]) -> [Float] {
      [9, 7].map { id in
        zip(table("transformer.wte.weight", id), hidden).reduce(Float(0)) { $0 + $1.0 * $1.1 }
      }
    }
    private func generate(
      _ request: TTSRequest, receive: @escaping @Sendable (TTSAudio) async throws -> Void
    ) async throws {
      let text = try processor.validate(request)
      guard try processor.tokenizer.encode(text).count <= bundle.metadata.maximum_text_tokens else {
        throw TTSError.invalidRequest("Nano work unit exceeds its text token budget")
      }
      try await load()
      var global = cache(layers: 12, capacity: bundle.metadata.context_capacity)
      var hidden = try await prefill(processor.prompt(text, reference: reference), state: &global)
      var random = NanoRandom(state: request.seed)
      var history = [Set<Int>](repeating: [], count: 16)
      var pending: [Int32] = []
      var generated = 0
      let stream = try await codec.beginStream()
      do {
        for _ in 0..<bundle.metadata.maximum_generated_frames {
          try Task.checkCancellation()
          var state = cache(layers: 1, capacity: 17)
          let decision = try await local(hidden, state: &state)
          let next = try sample(
            control(decision), temperature: bundle.metadata.text_temperature, topK: 2, topP: 1,
            seen: [], random: &random)
          if next == 1 {
            guard generated > 0 else {
              throw TTSError.invalidRequest("Nano ended before producing audio")
            }
            if !pending.isEmpty {
              try await receive(
                try TTSAudio(
                  pcm: try await codec.append(codes: pending, to: stream), sampleRate: 48000,
                  channels: 2))
            }
            TTSGenerationLog.attempt(
              completed: true, model: "mossNanoTTS", statistics: &generationStatistics)
            try await codec.endStream(stream)
            return
          }
          var input = table("transformer.wte.weight", 9)
          var codes: [Int32] = []
          for book in 0..<16 {
            let output = try await local(input, state: &state)
            let id = try sample(
              logits(output, book: book), temperature: bundle.metadata.audio_temperature,
              topK: bundle.metadata.audio_top_k, topP: bundle.metadata.audio_top_p,
              seen: history[book], random: &random)
            codes.append(Int32(id))
            history[book].insert(id)
            input = table("audio_embeddings.\(book).weight", id)
          }
          pending += codes
          generated += 1
          if pending.count == 16 * 16 {
            try await receive(
              try TTSAudio(
                pcm: try await codec.append(codes: pending, to: stream), sampleRate: 48000,
                channels: 2))
            pending.removeAll(keepingCapacity: true)
          }
          hidden = Self.vector(
            try await run(
              "global", entry: "decode", input: embed([9] + codes, positions: 1), count: 1,
              state: &global), position: 0)
        }
        TTSGenerationLog.attempt(
          completed: false, model: "mossNanoTTS", statistics: &generationStatistics)
        throw TTSError.invalidRequest(
          "Nano reached its generation limit without completing the text")
      } catch {
        try? await codec.endStream(stream)
        throw error
      }
    }
    private func sample(
      _ values: [Float], temperature: Float, topK: Int, topP: Float, seen: Set<Int>,
      random: inout NanoRandom
    ) throws -> Int {
      let candidates = try MOSSNanoSampling.candidates(
        values, temperature: temperature, topK: topK, topP: topP,
        repetitionPenalty: bundle.metadata.audio_repetition_penalty, seen: seen)
      guard bundle.metadata.do_sample else { return candidates[0].id }
      let limit = random.uniform() * candidates.reduce(0.0) { $0 + $1.weight }
      var cumulative = 0.0
      for candidate in candidates {
        cumulative += candidate.weight
        if cumulative > limit { return candidate.id }
      }
      return candidates.last!.id
    }
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
      try requireIdle(&busy, TTSError.busy)
      defer { busy = false }
      let sink = NanoPCMCollector()
      let parts = try processor.units(
        processor.validate(request), maximumTokens: bundle.metadata.maximum_text_tokens)
      for (index, text) in parts.enumerated() {
        var unit = request
        unit.input = .text(text)
        unit.seed = request.seed &+ UInt64(index)
        try await generate(unit) { await sink.append($0.pcm) }
      }
      return try TTSAudio(pcm: await sink.values, sampleRate: 48000, channels: 2)
    }
    package func checkLanguage(
      text: String, rows: [Int32], globalExpected: [Float], localInputs: [Float],
      localExpected: [Float]
    ) async throws -> [String: Double] {
      guard !busy, globalExpected.count == 768, localInputs.count == 17 * 768,
        localExpected.count == 17 * 768
      else {
        throw TTSError.invalidRequest("Invalid Nano language fixture")
      }
      guard try processor.prompt(text, reference: reference) == rows else {
        throw TTSError.invalidRequest("Nano prompt differs from native")
      }
      busy = true
      defer { busy = false }
      try await load()
      func rms(_ value: [Float], _ expected: [Float]) -> Double {
        let numerator = zip(value, expected).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }
        let denominator = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
        return sqrt(numerator / max(denominator, 1e-30))
      }
      var global = cache(layers: 12, capacity: 1024)
      let actual = try await prefill(rows, state: &global)
      var localState = cache(layers: 1, capacity: 17)
      var errors: [Double] = []
      for position in 0..<17 {
        let range = position * 768..<(position + 1) * 768
        errors.append(
          rms(
            try await local(Array(localInputs[range]), state: &localState),
            Array(localExpected[range])))
      }
      return [
        "global_relative_rms": rms(actual, globalExpected),
        "maximum_cached_local_relative_rms": errors.max()!,
      ]
    }
    private static func zeros(_ shape: [Int]) -> NDArray {
      array([Float16](repeating: 0, count: shape.reduce(1, *)), shape)
    }
    private static func array(_ values: [Float16], _ shape: [Int]) -> NDArray {

      NDArray.float16Array(values, shape: shape)
    }
    private static func vector(_ source: NDArray, position: Int) -> [Float] {
      source.view(as: Float16.self).withUnsafePointer { values, shape, strides in
        (0..<shape[1]).map { Float(values[$0 * strides[1] + position * strides[3]]) }
      }
    }
    private static func append(
      _ source: NDArray, to destination: inout NDArray, position: Int, count: Int
    ) {
      source.view(as: Float16.self).withUnsafePointer { values, shape, strides in
        destination.mutableView(as: Float16.self).withUnsafeMutablePointer {
          output, _, outStrides in
          for channel in 0..<shape[1] {
            for t in 0..<count {
              output[channel * outStrides[1] + (position + t) * outStrides[3]] =
                values[channel * strides[1] + t * strides[3]]
            }
          }
        }
      }
    }
  }

  private actor NanoPCMCollector {
    var values: [Float] = []
    func append(_ pcm: [Float]) { values += pcm }
  }
  private struct NanoRandom {
    var state: UInt64
    mutating func uniform() -> Double {
      state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
      return (Double(state >> 11) + 0.5) / 9_007_199_254_740_992
    }
  }

  extension MOSSNanoSynthesizer: TTSBatchSessionBackend, TTSIncrementalUnitBackend {
    package nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
      .init(maximumBatchSize: 1, incrementalAudio: true, supportsSeed: true)
    }
    package func planRequests(_ requests: [TTSRequest]) throws -> [TTSWorkUnit] {
      try requests.enumerated().flatMap { index, request in
        let text = try processor.validate(request)
        return try processor.units(text, maximumTokens: bundle.metadata.maximum_text_tokens)
          .enumerated().map { part, text in
            var unit = request
            unit.input = .text(text)
            unit.seed = request.seed &+ UInt64(part)
            return TTSWorkUnit(order: [index, part], request: unit)
          }
      }
    }
    package func batchCount(for units: ArraySlice<TTSWorkUnit>) -> Int { units.isEmpty ? 0 : 1 }
    package func renderBatch(_ units: [TTSWorkUnit]) async throws -> [TTSOutputChunk] {
      var output: [TTSOutputChunk] = []
      for unit in units {
        output.append(
          TTSOutputChunk(
            order: unit.order, input: unit.request.input, audio: try await synthesize(unit.request))
        )
      }
      return output
    }
    package func streamUnit(
      _ request: TTSRequest, receive: @escaping @Sendable (TTSAudio) async throws -> Void
    ) async throws {
      try requireIdle(&busy, TTSError.busy)
      defer { busy = false }
      try await generate(request, receive: receive)
    }
  }
#endif
