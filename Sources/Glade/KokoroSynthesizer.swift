import Foundation

#if canImport(CoreAI)
  import CoreAI
  import os

  /// Parallel Kokoro synthesis with original recurrent prediction and signal math.
  /// The default uses the bundle's individually qualified stage preferences.
  public actor KokoroSynthesizer {
    public enum ComputePolicy: String, Sendable { case automatic, gpu, cpu }
    public let bundle: KokoroModelBundle
    public let maximumBatchSize: Int
    private let cpu: KokoroCPU
    private let signal: KokoroSignal
    private let computePolicy: ComputePolicy
    private let initialLanguage: MisakiLanguage
    private let timing: (@Sendable (String, Double) -> Void)?
    private let diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private var functions: [String: InferenceFunction] = [:]
    private var voicePacks: [String: [Float]] = [:]
    var textFrontend: MisakiPhonemizer?
    func ensureTextFrontend(language: MisakiLanguage) throws -> MisakiPhonemizer {
      guard bundle.languages.contains(language) else {
        throw TTSError.unsupportedInput("This Kokoro bundle does not provide \(language.name)")
      }
      if let textFrontend, textFrontend.language == language { return textFrontend }
      textFrontend = nil
      let frontend = try MisakiPhonemizer(directory: bundle.frontendDirectory, language: language)
      textFrontend = frontend
      return frontend
    }
    private var busy = false
    private let signposter = OSSignposter(subsystem: "Glade", category: "Kokoro")

    public init(
      bundle: KokoroModelBundle, computePolicy: ComputePolicy = .automatic,
      frontendLanguage: MisakiLanguage? = nil,
      maximumBatchSize: Int? = nil,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      let batch = maximumBatchSize ?? bundle.vocoderBatchCapacity
      guard (1...bundle.vocoderBatchCapacity).contains(batch) else {
        throw TTSError.invalidRequest("Batch size exceeds the Kokoro bundle's capacity")
      }
      self.bundle = bundle
      self.maximumBatchSize = batch
      initialLanguage = frontendLanguage ?? bundle.voiceLanguages[bundle.defaultVoice]!
      self.computePolicy = computePolicy
      timing = stageTiming
      diagnostic = diagnosticOutput
      cpu = try KokoroCPU(directory: bundle.directory)
      signal = try KokoroSignal(cpu: cpu)
    }

    public func prepare() async throws {
      guard !busy else { throw KokoroError.invalidBundle("synthesis is busy") }
      busy = true
      defer { busy = false }
      try await loadFunctions()
    }

    /// Experimental throughput path. Front stages and recurrence preserve each
    /// utterance independently; the generator evaluates several lanes together.
    /// Results remain in input order, and the final incomplete batch is padded
    /// with a duplicate valid lane, never with an empty normalization mask.
    public func synthesizeBatch(
      phonemes: [String], voice: String = "af_heart", speed: Float = 1,
      seed: UInt64 = 42
    ) async throws -> [KokoroSynthesis] {
      try await synthesizeBatch(
        phonemes: phonemes, voice: voice, speed: speed,
        seeds: phonemes.indices.map { seed &+ UInt64($0) })
    }

    package func synthesizeBatch(
      phonemes: [String], voice: String, speed: Float,
      seeds: [UInt64]
    ) async throws -> [KokoroSynthesis] {
      guard !busy else { throw KokoroError.invalidBundle("synthesis is busy") }
      guard !phonemes.isEmpty, phonemes.count == seeds.count,
        phonemes.count <= bundle.vocoderBatchCapacity,
        speed.isFinite, speed > 0
      else { throw KokoroError.invalidBundle("invalid synthesis batch") }
      busy = true
      defer { busy = false }
      try await loadFunctions()
      var inputs: [PreparedAcoustics] = []
      for (index, text) in phonemes.enumerated() {
        try Task.checkCancellation()
        inputs.append(
          try await prepareAcoustics(
            phonemes: text, voice: voice, speed: speed, seed: seeds[index],
            gaussianNoise: nil, tokenDurations: nil))
      }
      return try await render(inputs)
    }

    private struct PreparedAcoustics {
      let latent: NDArray
      let harmonics: [Float16]
      let timbre: [Float16]
      let frameCount: Int
      let durations: [Int]
    }

    private func loadFunctions() async throws {
      _ = try ensureTextFrontend(language: textFrontend?.language ?? initialLanguage)
      for name in bundle.modelNames where functions[name] == nil {
        let options: SpecializationOptions
        switch computePolicy {
        case .automatic:
          switch bundle.computeUnits[name] {
          case "neural_engine": options = .init(preferredComputeUnitKind: .neuralEngine)
          case "gpu": options = .init(preferredComputeUnitKind: .gpu)
          default: options = .cpuOnly
          }
        case .gpu: options = .init(preferredComputeUnitKind: .gpu)
        case .cpu: options = .cpuOnly
        }
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
          options: options, names: ["main"], onRetry: { _ in })
        functions[name] = loaded["main"]
        timing?("prepare_" + name, ProcessInfo.processInfo.systemUptime - start)
      }
    }

    public func unload() throws {
      guard !busy else { throw KokoroError.invalidBundle("synthesis is busy") }
      functions.removeAll()
      voicePacks.removeAll()
    }

    /// `gaussianNoise` is an optional original-source fixture for numerical
    /// qualification. Normal callers use the deterministic seeded generator.
    public func synthesize(
      phonemes: String, voice: String = "af_heart", speed: Float = 1,
      seed: UInt64 = 42, gaussianNoise: [Float]? = nil,
      tokenDurations: [Int]? = nil
    ) async throws -> KokoroSynthesis {
      guard !busy else { throw KokoroError.invalidBundle("synthesis is busy") }
      guard speed.isFinite, speed > 0 else {
        throw KokoroError.invalidBundle("speed must be finite and positive")
      }
      busy = true
      defer { busy = false }
      try await loadFunctions()
      let input = try await prepareAcoustics(
        phonemes: phonemes, voice: voice, speed: speed, seed: seed,
        gaussianNoise: gaussianNoise, tokenDurations: tokenDurations)
      return try await render([input])[0]
    }

    private func prepareAcoustics(
      phonemes: String, voice: String, speed: Float, seed: UInt64,
      gaussianNoise: [Float]?, tokenDurations: [Int]?
    ) async throws -> PreparedAcoustics {
      let tokens = try bundle.tokens(for: phonemes)
      let t = tokens.count
      guard bundle.voices.contains(voice) else {
        throw KokoroError.invalidBundle("unknown voice \(voice)")
      }
      if voicePacks[voice] == nil {
        voicePacks[voice] = try ParakeetFeatures.floats(
          bundle.directory.appendingPathComponent(voice + ".f32"))
      }
      let pack = voicePacks[voice]!
      let row = phonemes.unicodeScalars.count - 1
      guard pack.count.isMultiple(of: 256), row < pack.count / 256 else {
        throw KokoroError.invalidBundle("invalid voice style table")
      }
      let style = Array(pack[row * 256..<(row + 1) * 256])
      let timbre = Array(style[..<128])
      let prosodyStyle = Array(style[128...])

      var start = ProcessInfo.processInfo.systemUptime
      let embedding = try cpu.tensor("bert.embeddings.word_embeddings.weight", shape: [178, 128])
      let textEmbedding = try cpu.tensor("text_encoder.embedding.weight", shape: [178, 512])
      var embeddings = [Float16](repeating: 0, count: bundle.tokenCapacity * 128)
      var textValues = [Float16](repeating: 0, count: bundle.tokenCapacity * 512)
      for position in 0..<bundle.tokenCapacity {
        let id = position < t ? Int(tokens[position]) : 0
        for c in 0..<128 {
          embeddings[position * 128 + c] = Float16(cpu.weights[embedding.offset + id * 128 + c])
        }
        for c in 0..<512 {
          textValues[c * bundle.tokenCapacity + position] = Float16(
            cpu.weights[textEmbedding.offset + id * 512 + c])
        }
      }
      let textOutputs = try await run(
        "text",
        inputs: [
          "embeddings": Self.array(embeddings, shape: [1, bundle.tokenCapacity, 128]),
          "text_embedding": Self.array(textValues, shape: [1, 512, 1, bundle.tokenCapacity]),
          "valid": Self.array(
            Self.mask(t, capacity: bundle.tokenCapacity), shape: [1, bundle.tokenCapacity]),
        ])
      let bert = try Self.timeMajor(textOutputs, key: "bert", channels: 512, frames: t)
      let cnn = try Self.timeMajor(textOutputs, key: "text", channels: 512, frames: t)
      timing?("text_with_packing", ProcessInfo.processInfo.systemUptime - start)
      try diagnostic?("bert", bert)

      start = ProcessInfo.processInfo.systemUptime
      let encoding = try cpu.durationEncoding(bert: bert, frames: t, style: prosodyStyle)
      let predictedDurations = try cpu.durations(
        encoding: encoding, tokens: t, speed: speed, capacity: bundle.frameCapacity)
      let durations = tokenDurations ?? predictedDurations
      guard durations.count == t, durations.allSatisfy({ $0 > 0 && $0 <= bundle.frameCapacity })
      else {
        throw KokoroError.invalidBundle("invalid supplied token durations")
      }
      let frameCount = durations.reduce(0, +)
      guard frameCount <= bundle.frameCapacity else { throw KokoroError.audioTooLong }
      let encodedText = try cpu.bidirectional("text_encoder.lstm", input: cnn, frames: t)
      var expanded: [Float] = []
      var asr: [Float] = []
      expanded.reserveCapacity(frameCount * 640)
      asr.reserveCapacity(frameCount * 512)
      for token in 0..<t {
        for _ in 0..<durations[token] {
          expanded += encoding[token * 640..<(token + 1) * 640]
          asr += encodedText[token * 512..<(token + 1) * 512]
        }
      }
      let shared = try cpu.bidirectional("predictor.shared", input: expanded, frames: frameCount)
      timing?("cpu_recurrence_and_durations", ProcessInfo.processInfo.systemUptime - start)
      try diagnostic?("duration_encoding", encoding)
      try diagnostic?("text_lstm", encodedText)
      try diagnostic?("shared", shared)

      let capacity = bundle.frameCapacity
      let valid = Self.array(Self.mask(frameCount, capacity: capacity), shape: [1, 1, 1, capacity])
      let valid2 = Self.array(
        Self.mask(frameCount * 2, capacity: capacity * 2), shape: [1, 1, 1, capacity * 2])
      let prosody = try await run(
        "prosody",
        inputs: [
          "shared": Self.packed(shared, channels: 512, frames: frameCount, capacity: capacity),
          "style": Self.array(prosodyStyle.map(Float16.init), shape: [1, 128]), "valid": valid,
          "valid2": valid2,
        ])
      let f0 = try Self.channelMajor(prosody, key: "f0", channels: 1, frames: frameCount * 2)
      let noise = try Self.channelMajor(prosody, key: "noise", channels: 1, frames: frameCount * 2)
      try diagnostic?("f0", f0)
      try diagnostic?("noise", noise)
      let acoustic = try await run(
        "acoustic",
        inputs: [
          "asr": Self.packed(asr, channels: 512, frames: frameCount, capacity: capacity),
          "f0": prosody["f0"]!, "noise": prosody["noise"]!,
          "style": Self.array(timbre.map(Float16.init), shape: [1, 128]), "valid": valid,
          "valid2": valid2,
        ])
      try diagnostic?(
        "latent", Self.channelMajor(acoustic, key: "latent", channels: 512, frames: frameCount * 2))

      start = ProcessInfo.processInfo.systemUptime
      let harmonics = try signal.harmonics(f0: f0, seed: seed, gaussian: gaussianNoise)
      timing?("cpu_source_and_stft", ProcessInfo.processInfo.systemUptime - start)
      try diagnostic?("harmonics", harmonics)
      let spectrumFrames = frameCount * 120 + 1
      let spectrumCapacity = bundle.spectrumCapacity
      var harmonicValues = [Float16](repeating: 0, count: 22 * spectrumCapacity)
      for c in 0..<22 {
        for t in 0..<spectrumFrames {
          harmonicValues[c * spectrumCapacity + t] = Float16(harmonics[c * spectrumFrames + t])
        }
      }
      return PreparedAcoustics(
        latent: acoustic["latent"]!, harmonics: harmonicValues,
        timbre: timbre.map(Float16.init), frameCount: frameCount, durations: durations)
    }

    private func render(_ inputs: [PreparedAcoustics]) async throws -> [KokoroSynthesis] {
      let lanes = bundle.vocoderBatchCapacity
      let capacity = bundle.frameCapacity
      let spectrumCapacity = bundle.spectrumCapacity
      var latent = [Float16]()
      var harmonics = [Float16]()
      var style = [Float16]()
      var valid20 = [Float16]()
      var valid120 = [Float16]()
      for lane in 0..<lanes {
        let input = inputs[lane < inputs.count ? lane : 0]
        if lanes > 1 {
          let values = try Self.channelMajor(
            ["latent": input.latent], key: "latent", channels: 512, frames: capacity * 2)
          latent += values.map(Float16.init)
        }
        harmonics += input.harmonics
        style += input.timbre
        valid20 += Self.mask(input.frameCount * 20, capacity: capacity * 20)
        valid120 += Self.mask(input.frameCount * 120 + 1, capacity: spectrumCapacity)
      }
      let vocoder = try await run(
        "vocoder",
        inputs: [
          "latent": lanes == 1
            ? inputs[0].latent : Self.array(latent, shape: [lanes, 512, 1, capacity * 2]),
          "harmonics": Self.array(harmonics, shape: [lanes, 22, 1, spectrumCapacity]),
          "style": Self.array(style, shape: [lanes, 128]),
          "valid20": Self.array(valid20, shape: [lanes, 1, 1, capacity * 20]),
          "valid120": Self.array(valid120, shape: [lanes, 1, 1, spectrumCapacity]),
        ])
      var results: [KokoroSynthesis] = []
      for (lane, input) in inputs.enumerated() {
        let frames = input.frameCount * 120 + 1
        let spectrum = try Self.channelMajor(
          vocoder, key: "spectrum", channels: 22, frames: frames, lane: lane)
        try diagnostic?(lanes == 1 ? "spectrum" : "spectrum_\(lane)", spectrum)
        let start = ProcessInfo.processInfo.systemUptime
        let pcm = try signal.inverse(spectrum: spectrum, frames: frames)
        timing?("cpu_istft", ProcessInfo.processInfo.systemUptime - start)
        results.append(KokoroSynthesis(pcm: pcm, tokenDurations: input.durations))
      }
      return results
    }

    private func run(_ stage: String, inputs: [String: NDArray]) async throws -> [String: NDArray] {
      try Task.checkCancellation()
      let name: StaticString =
        switch stage {
        case "text": "Kokoro text"
        case "prosody": "Kokoro prosody"
        case "acoustic": "Kokoro acoustic"
        default: "Kokoro vocoder"
        }
      let interval = signposter.beginInterval(name, id: signposter.makeSignpostID())
      defer { signposter.endInterval(name, interval) }
      let start = ProcessInfo.processInfo.systemUptime
      var result = try await functions[stage]!.run(inputs: inputs)
      timing?(stage, ProcessInfo.processInfo.systemUptime - start)
      var output: [String: NDArray] = [:]
      let names: [String]
      switch stage {
      case "text": names = ["bert", "text"]
      case "prosody": names = ["f0", "noise"]
      case "acoustic": names = ["latent"]
      default: names = ["spectrum"]
      }
      for name in names {
        guard let array = result.remove(name)?.ndArray else {
          throw KokoroError.invalidBundle("missing \(name)")
        }
        output[name] = array
      }
      return output
    }

    private static func array(_ values: [Float16], shape: [Int]) -> NDArray {
      var result = NDArray(shape: shape, scalarType: .float16)
      var view = result.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return result
    }
    private static func mask(_ frames: Int, capacity: Int) -> [Float16] {
      (0..<capacity).map { $0 < frames ? 1 : 0 }
    }
    private static func packed(_ values: [Float], channels: Int, frames: Int, capacity: Int)
      -> NDArray
    {
      var packed = [Float16](repeating: 0, count: channels * capacity)
      for t in 0..<frames {
        for c in 0..<channels { packed[c * capacity + t] = Float16(values[t * channels + c]) }
      }
      return array(packed, shape: [1, channels, 1, capacity])
    }
    private static func channelMajor(
      _ outputs: [String: NDArray], key: String, channels: Int, frames: Int, lane: Int = 0
    ) throws -> [Float] {
      guard let array = outputs[key] else { throw KokoroError.invalidBundle("missing \(key)") }
      let shape = array.shape
      guard array.scalarType == .float16, shape.count == 4, lane >= 0, lane < shape[0],
        shape[1] == channels, shape[2] == 1, frames > 0, frames <= shape[3]
      else {
        throw KokoroError.invalidBundle("invalid \(key) output shape or scalar type")
      }
      let values = array.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        var result = [Float]()
        result.reserveCapacity(channels * frames)
        for c in 0..<channels {
          for t in 0..<frames {
            result.append(Float(p[lane * strides[0] + c * strides[1] + t * strides[3]]))
          }
        }
        return result
      }
      guard values.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
      return values
    }
    private static func timeMajor(
      _ outputs: [String: NDArray], key: String, channels: Int, frames: Int
    ) throws -> [Float] {
      let source = try channelMajor(outputs, key: key, channels: channels, frames: frames)
      var result = [Float](repeating: 0, count: source.count)
      for c in 0..<channels {
        for t in 0..<frames { result[t * channels + c] = source[c * frames + t] }
      }
      return result
    }
  }
#endif
