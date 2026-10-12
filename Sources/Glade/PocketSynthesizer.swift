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

  /// Pocket's autoregressive one-step LSD and stateful Mimi audio decoder.
  public actor PocketSynthesizer {
    public private(set) var bundle: PocketModelBundle
    private var tokenizer: PocketTokenizer
    private var embeddings: [Float16], projection: [Float], bos: [Float]
    private var voiceKeys, voiceValues: [Float16]
    private var activeVoice: String
    private var voicePrefixPositions: Int { bundle.voicePrefixes[activeVoice]! }
    private let policy: KokoroSynthesizer.ComputePolicy
    private let codecBatchSize: Int
    private let timing: (@Sendable (String, Double) -> Void)?
    private var functions: [String: InferenceFunction] = [:]
    private var fullCodecMasks: [Int: NDArray] = [:]
    private var busy = false
    private let signposter = OSSignposter(subsystem: "Glade", category: "Pocket")

    public init(
      bundle: PocketModelBundle, computePolicy: KokoroSynthesizer.ComputePolicy = .automatic,
      codecBatchSize: Int = 8, language: String? = nil, voice: String? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      let selection = try bundle.selection(language: language, voice: voice)
      let bundle = try bundle.selecting(selection.language)
      self.bundle = bundle
      activeVoice = selection.voice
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
      let count = 6 * 16 * bundle.voicePrefixes[voice]! * 64
      return Resources(
        tokenizer: try PocketTokenizer(
          data: Data(contentsOf: bundle.directory.appending(path: "tokenizer.json"))),
        embeddings: try load("embeddings.f16", Float16.self, count: 4001 * 1024),
        keys: try load(voice + "-keys.f16", Float16.self, count: count),
        values: try load(voice + "-values.f16", Float16.self, count: count),
        projection: try load("input-projection.f32", Float.self, count: 1024 * 32),
        bos: try load("bos.f32", Float.self, count: 32))
    }
    private func select(language: String?, voice: String?) throws {
      let selection = try bundle.selection(
        language: language, voice: voice ?? (language == nil ? activeVoice : nil))
      guard selection.language.id != bundle.language || selection.voice != activeVoice else {
        return
      }
      let next = try bundle.selecting(selection.language)
      let resources = try Self.resources(bundle: next, voice: selection.voice)
      if next.language != bundle.language {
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
      try bundle.selection(language: request.language, voice: request.voice).language.id
    }
    func textChunks(_ text: String, language: String? = nil, voice: String? = nil) throws
      -> [String]
    {
      guard !busy else { throw PocketError.busy }
      try select(language: language, voice: voice)
      return try PocketText.chunks(text, tokenizer: tokenizer, configuration: bundle.preprocessing)
    }

    public func prepare() async throws {
      guard !busy else { throw PocketError.busy }
      busy = true
      defer { busy = false }
      try await load()
    }
    public func unload() throws {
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
      let chunks = try PocketText.chunks(
        text, tokenizer: tokenizer, configuration: bundle.preprocessing)
      var pcm = [Float]()
      var frames = 0
      var rng = PocketNoise(seed: seed)
      for text in chunks {
        let prepared = try PocketText.prepare(text, configuration: bundle.preprocessing)
        let ids = tokenizer.encode(prepared.text)
        let maximumFrames = Int(ceil((Double(ids.count) / 3 + 2) * 12.5))
        guard !ids.isEmpty,
          voicePrefixPositions + ids.count + maximumFrames <= bundle.contextCapacity
        else {
          throw PocketError.invalidBundle(
            "utterance exceeds the full-history cache; supply sentence-sized text")
        }
        var keys = cache(layers: 6, heads: 16, capacity: bundle.contextCapacity, prefix: voiceKeys)
        var values = cache(
          layers: 6, heads: 16, capacity: bundle.contextCapacity, prefix: voiceValues)
        var offset = voicePrefixPositions
        for start in stride(from: 0, to: ids.count, by: bundle.prefillPositions) {
          let count = min(bundle.prefillPositions, ids.count - start)
          let q = bundle.prefillPositions
          var hidden = [Float16](repeating: 0, count: 1024 * q)
          for i in 0..<count {
            for c in 0..<1024 { hidden[c * q + i] = embeddings[ids[start + i] * 1024 + c] }
          }
          let rotary = Self.rotary(q, offset: offset)
          let result = try await run(
            "language/prefill",
            inputs: [
              "hidden": Self.array(hidden, [1, 1024, 1, q]),
              "cos": rotary.0, "sin": rotary.1,
              "mask": Self.mask(q, past: offset, capacity: bundle.contextCapacity),
              "keys": keys, "values": values, "noise": Self.zeros([1, 32, 1, q]),
            ])
          updateCache(try output(result, "next_keys"), to: &keys, at: offset, count: count)
          updateCache(try output(result, "next_values"), to: &values, at: offset, count: count)
          offset += count
        }
        var codec = CodecState(
          keys: Self.zeros([2, 8, 256, 64]), values: Self.zeros([2, 8, 256, 64]),
          convolution: Self.zeros([1, bundle.codecStateCount, 1, 1]))
        var latent = bos
        var eosStep: Int?
        var completed = false
        var pending = [[Float]]()
        for step in 0..<maximumFrames {
          try Task.checkCancellation()
          var hidden = [Float](repeating: 0, count: 1024)
          stt_sgemv(false, 1024, 32, 1, projection, 32, latent, 1, 0, &hidden, 1)
          let rotary = Self.rotary(1, offset: offset)
          let result = try await run(
            "language/decode",
            inputs: [
              "hidden": Self.array(hidden.map(Float16.init), [1, 1024, 1, 1]),
              "cos": rotary.0, "sin": rotary.1,
              "mask": Self.mask(1, past: offset, capacity: bundle.contextCapacity),
              "keys": keys, "values": values,
              "noise": Self.array(
                (0..<32).map { _ in Float16(rng.normal() * sqrt(0.3)) }, [1, 32, 1, 1]),
            ])
          updateCache(try output(result, "next_keys"), to: &keys, at: offset, count: 1)
          updateCache(try output(result, "next_values"), to: &values, at: offset, count: 1)
          offset += 1
          latent = try Self.floats(output(result, "latent"))
          if try Self.floats(output(result, "eos"))[0] > -4, eosStep == nil, step >= 6 {
            eosStep = step
          }
          if let eosStep, step >= eosStep + prepared.framesAfterEOS {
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
      let positions = count * 16
      var input = [Float16](repeating: 0, count: count * 32)
      for c in 0..<32 { for i in 0..<count { input[c * count + i] = Float16(batch[i][c]) } }
      let r = Self.rotary(positions, offset: offset)
      let mask: NDArray
      if past == 256 {
        if let cached = fullCodecMasks[positions] {
          mask = cached
        } else {
          mask = Self.mask(positions, past: past, capacity: 256, context: 250)
          fullCodecMasks[positions] = mask
        }
      } else {
        mask = Self.mask(positions, past: past, capacity: 256, context: 250)
      }
      let audio = try await run(
        "codec/" + (count == 1 ? "main" : "batch_\(count)"),
        inputs: [
          "latent": Self.array(input, [1, 32, 1, count]), "cos": r.0, "sin": r.1,
          "mask": mask, "keys": next.keys, "values": next.values, "state": next.convolution,
        ])
      let updateBegin = ProcessInfo.processInfo.systemUptime
      Self.advance(try output(audio, "next_keys"), cache: &next.keys, past: past, count: positions)
      Self.advance(
        try output(audio, "next_values"), cache: &next.values, past: past, count: positions)
      next.past = min(256, past + positions)
      next.offset += positions
      next.convolution = try output(audio, "next_state")
      timing?("host/codec_state", ProcessInfo.processInfo.systemUptime - updateBegin)
      var values = try Self.floats(output(audio, "pcm"))
      guard values.count == count * 1920, values.allSatisfy(\.isFinite) else {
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
        name.hasPrefix("codec/")
        ? ["pcm", "next_keys", "next_values", "next_state"]
        : [name == "language/prefill" ? "condition" : "latent", "eos", "next_keys", "next_values"]
      for key in keys {
        guard let array = result.remove(key)?.ndArray else {
          throw PocketError.invalidBundle("missing output \(key)")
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
    private static func append(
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
                  destination.update(from: source, count: 64)
                } else {
                  for d in 0..<64 { destination[d * ds[3]] = source[d * ss[3]] }
                }
              }
            }
          }
        }
      }
    }
    private static func advance(_ source: NDArray, cache: inout NDArray, past: Int, count: Int) {
      let overflow = max(0, past + count - 256)
      if overflow > 0 {
        cache.mutableView(as: Float16.self).withUnsafeMutablePointer { p, shape, s in
          for l in 0..<shape[0] {
            for h in 0..<shape[1] {
              let start = p + l * s[0] + h * s[1]
              if s[3] == 1, s[2] == 64 {
                memmove(
                  start, start + overflow * 64,
                  (past - overflow) * 64 * MemoryLayout<Float16>.stride)
              } else {
                for t in 0..<(past - overflow) {
                  for d in 0..<64 {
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
    private static func rotary(_ count: Int, offset: Int) -> (NDArray, NDArray) {
      var c = [Float16]()
      var s = [Float16]()
      for t in 0..<count {
        for d in 0..<32 {
          let angle = Float(t + offset) * rotaryFrequencies[d]
          c.append(Float16(cosf(angle)))
          s.append(Float16(sinf(angle)))
        }
      }
      return (array(c, [1, 1, count, 32]), array(s, [1, 1, count, 32]))
    }
    private static let rotaryFrequencies = (0..<32).map { Float(pow(10000, -Double($0) / 32)) }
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
