import Foundation

#if canImport(CoreAI)
  import CoreAI
  import os

  /// Paradee synthesis with native recurrence and the released version-specific waveform head.
  public actor ParadeeSynthesizer {
    public let bundle: ParadeeModelBundle
    private let cpu: ParadeeCPU
    private enum WaveformRenderer {
      case istftPhaseCorrected(KokoroSignal, ParadeePhaseLock)
      case sourceFilterV2(ParadeeSignal)
    }
    private let renderer: WaveformRenderer
    private let policy: KokoroSynthesizer.ComputePolicy
    private let timing: (@Sendable (String, Double) -> Void)?
    private let diagnostic: (@Sendable (String, [Float]) throws -> Void)?
    private var functions: [String: InferenceFunction] = [:]
    var textFrontend: MisakiPhonemizer?
    func ensureTextFrontend() throws -> MisakiPhonemizer {
      if let textFrontend { return textFrontend }
      let frontend = try MisakiPhonemizer(directory: bundle.frontendDirectory)
      textFrontend = frontend
      return frontend
    }
    private var busy = false
    private let signposter = OSSignposter(subsystem: "Glade", category: "Paradee")
    public init(
      bundle: ParadeeModelBundle, computePolicy: KokoroSynthesizer.ComputePolicy = .automatic,
      stageTiming: (@Sendable (String, Double) -> Void)? = nil,
      diagnosticOutput: (@Sendable (String, [Float]) throws -> Void)? = nil
    ) throws {
      self.bundle = bundle
      policy = computePolicy
      timing = stageTiming
      diagnostic = diagnosticOutput
      cpu = try ParadeeCPU(directory: bundle.directory, float16Storage: bundle.cpuFloat16Storage)
      switch bundle.architecture {
      case .istftPhaseCorrected:
        renderer = try .istftPhaseCorrected(KokoroSignal(cpu: cpu.engine), ParadeePhaseLock())
      case .sourceFilterV2:
        renderer = try .sourceFilterV2(ParadeeSignal(directory: bundle.directory))
      }
    }
    public func prepare() async throws {
      guard !busy else { throw KokoroError.invalidBundle("synthesis is busy") }
      busy = true
      defer { busy = false }
      try await load()
    }
    private func load() async throws {
      _ = try ensureTextFrontend()
      for name in bundle.modelNames where functions[name] == nil {
        let options: SpecializationOptions
        switch policy {
        case .cpu: options = .cpuOnly
        case .gpu: options = .init(preferredComputeUnitKind: .gpu)
        case .automatic:
          switch bundle.computeUnits[name] {
          case "neural_engine": options = .init(preferredComputeUnitKind: .neuralEngine)
          case "gpu": options = .init(preferredComputeUnitKind: .gpu)
          default: options = .cpuOnly
          }
        }
        let start = ProcessInfo.processInfo.systemUptime
        let values = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: name),
          options: options, names: ["main"], onRetry: { _ in })
        functions[name] = values["main"]
        timing?("prepare_" + name, ProcessInfo.processInfo.systemUptime - start)
      }
    }
    public func unload() throws {
      guard !busy else { throw KokoroError.invalidBundle("synthesis is busy") }
      functions.removeAll()
    }
    public func synthesize(
      phonemes: String, speed: Float = 1, seed: UInt64 = 42,
      gaussianNoise: [Float]? = nil, tokenDurations: [Int]? = nil
    ) async throws -> KokoroSynthesis {
      guard !busy, speed.isFinite, speed > 0 else {
        throw KokoroError.invalidBundle("invalid synthesis request")
      }
      busy = true
      defer { busy = false }
      try await load()
      let ids = try bundle.tokens(for: phonemes)
      let tokens = ids.count
      let embeddings = try cpu.engine.tensor(
        "bert.embeddings.word_embeddings.weight", shape: [178, 128])
      let textEmbedding = try cpu.engine.tensor("text_encoder.embedding.weight", shape: [178, 192])
      var values = [Float16](repeating: 0, count: bundle.tokenCapacity * 128)
      var cnnValues = [Float16](repeating: 0, count: bundle.tokenCapacity * 192)
      for t in 0..<bundle.tokenCapacity {
        let id = t < tokens ? Int(ids[t]) : 0
        for c in 0..<128 {
          values[t * 128 + c] = Float16(cpu.engine.weights[embeddings.offset + id * 128 + c])
        }
        for c in 0..<192 {
          cnnValues[c * bundle.tokenCapacity + t] = Float16(
            cpu.engine.weights[textEmbedding.offset + id * 192 + c])
        }
      }
      let text = try await run(
        "text",
        inputs: [
          "embeddings": array(values, [1, bundle.tokenCapacity, 128]),
          "text_embedding": array(cnnValues, [1, 192, 1, bundle.tokenCapacity]),
          "valid": array(mask(tokens, bundle.tokenCapacity), [1, bundle.tokenCapacity]),
        ])
      let bert = try timeMajor(text, "bert", 192, tokens)
      let cnn = try timeMajor(text, "text", 192, tokens)
      try diagnostic?("bert", bert)
      try diagnostic?("cnn", cnn)
      let start = ProcessInfo.processInfo.systemUptime
      let encoding = try cpu.durationEncoding(bert: bert, frames: tokens)
      let predicted = try cpu.durations(
        encoding, tokens: tokens, speed: speed, capacity: bundle.frameCapacity)
      let durations = tokenDurations ?? predicted
      guard durations.count == tokens,
        durations.allSatisfy({ $0 > 0 && $0 <= bundle.frameCapacity })
      else { throw KokoroError.invalidBundle("invalid token durations") }
      let count = durations.reduce(0, +)
      let capacity = bundle.frameCapacity
      guard count <= capacity else { throw KokoroError.audioTooLong }
      let asrTokens = try cpu.asrTokens(cnn, tokens: tokens)
      var expanded = [Float]()
      var asr = [Float]()
      expanded.reserveCapacity(count * 224)
      asr.reserveCapacity(count * 512)
      for t in 0..<tokens {
        for _ in 0..<durations[t] {
          expanded += encoding[t * 224..<(t + 1) * 224]
          asr += asrTokens[t * 512..<(t + 1) * 512]
        }
      }
      let shared = try cpu.engine.bidirectional("predictor.shared", input: expanded, frames: count)
      timing?("cpu_recurrence", ProcessInfo.processInfo.systemUptime - start)
      try diagnostic?("duration_encoding", encoding)
      try diagnostic?("asr_tokens", asrTokens)
      try diagnostic?("shared", shared)
      let valid = array(mask(count, capacity), [1, 1, 1, capacity])
      let valid2 = array(mask(count * 2, capacity * 2), [1, 1, 1, capacity * 2])
      let prosody = try await run(
        "prosody",
        inputs: [
          "shared": packed(shared, 192, count, capacity),
          "style": array(cpu.textStyle.map(Float16.init), [1, 32]), "valid": valid,
          "valid2": valid2,
        ])
      let f0 = try channelMajor(prosody, "f0", 1, count * 2)
      let noise = try channelMajor(prosody, "noise", 1, count * 2)
      try diagnostic?("f0", f0)
      try diagnostic?("noise", noise)
      let acoustic = try await run(
        "acoustic",
        inputs: [
          "asr": packed(asr, 512, count, capacity), "f0": prosody["f0"]!,
          "noise": prosody["noise"]!, "style": array(cpu.decoderStyle.map(Float16.init), [1, 16]),
          "valid": valid, "valid2": valid2,
        ])
      try diagnostic?("latent", channelMajor(acoustic, "latent", 128, count * 2))
      let pcm: [Float]
      switch renderer {
      case .istftPhaseCorrected(let signal, let phase):
        pcm = try await renderISTFT(
          latent: acoustic["latent"]!, f0: f0, count: count, signal: signal, phase: phase,
          seed: seed, gaussianNoise: gaussianNoise)
      case .sourceFilterV2(let signal):
        pcm = try await renderSourceFilter(
          latent: acoustic["latent"]!, valid: valid2, f0: f0, count: count, signal: signal,
          seed: seed, gaussianNoise: gaussianNoise)
      }
      return KokoroSynthesis(pcm: pcm, tokenDurations: durations)
    }
    private func renderSourceFilter(
      latent: NDArray, valid: NDArray, f0: [Float], count: Int, signal: ParadeeSignal,
      seed: UInt64, gaussianNoise: [Float]?
    ) async throws -> [Float] {
      let head = try await run("head", inputs: ["latent": latent, "valid": valid])
      let parameters = try channelMajor(head, "parameters", 1282, count * 2)
      let burst = try channelMajor(head, "burst", 96, count * 2)
      try diagnostic?("parameters", parameters)
      try diagnostic?("burst", burst)
      let begin = ProcessInfo.processInfo.systemUptime
      let pcm = try signal.render(
        parameters: parameters, burst: burst, f0: f0, seed: seed, gaussian: gaussianNoise,
        onStage: { name, seconds in self.timing?("source_filter_" + name, seconds) })
      try diagnostic?("waveform", pcm)
      timing?("source_filter", ProcessInfo.processInfo.systemUptime - begin)
      return pcm
    }
    private func renderISTFT(
      latent: NDArray, f0: [Float], count: Int, signal: KokoroSignal, phase: ParadeePhaseLock,
      seed: UInt64, gaussianNoise: [Float]?
    ) async throws -> [Float] {
      var begin = ProcessInfo.processInfo.systemUptime
      let source = try signal.source(
        f0: f0, seed: seed, gaussian: gaussianNoise, compactNoise: true)
      let harmonics = try signal.spectrum(source)
      timing?("source_and_stft", ProcessInfo.processInfo.systemUptime - begin)
      try diagnostic?("source", source)
      try diagnostic?("harmonics", harmonics)
      let frames = count * 120 + 1
      let capacity = bundle.frameCapacity
      let spectralCapacity = bundle.spectrumCapacity
      var harmonicValues = [Float16](repeating: 0, count: 22 * spectralCapacity)
      for c in 0..<22 {
        for t in 0..<frames {
          harmonicValues[c * spectralCapacity + t] = Float16(harmonics[c * frames + t])
        }
      }
      let vocoder = try await run(
        "vocoder",
        inputs: [
          "latent": latent,
          "harmonics": array(harmonicValues, [1, 22, 1, spectralCapacity]),
          "style": array(cpu.decoderStyle.map(Float16.init), [1, 16]),
          "valid20": array(mask(count * 20, capacity * 20), [1, 1, 1, capacity * 20]),
          "valid120": array(mask(frames, spectralCapacity), [1, 1, 1, spectralCapacity]),
        ])
      let spectrum = try channelMajor(vocoder, "spectrum", 22, frames)
      try diagnostic?("spectrum", spectrum)
      begin = ProcessInfo.processInfo.systemUptime
      let wave = try signal.inverse(spectrum: spectrum, frames: frames)
      try diagnostic?("waveform", wave)
      timing?("istft", ProcessInfo.processInfo.systemUptime - begin)
      begin = ProcessInfo.processInfo.systemUptime
      let pcm = try phase.apply(wave: wave, source: source, f0: f0)
      try diagnostic?("filtered", pcm)
      timing?("phase_lock", ProcessInfo.processInfo.systemUptime - begin)
      return pcm
    }
    private func run(_ stage: String, inputs: [String: NDArray]) async throws -> [String: NDArray] {
      try Task.checkCancellation()
      let label: StaticString =
        switch stage {
        case "text": "Paradee text"
        case "prosody": "Paradee prosody"
        case "acoustic": "Paradee acoustic"
        case "vocoder": "Paradee vocoder"
        default: "Paradee head"
        }
      let id = signposter.beginInterval(label, id: signposter.makeSignpostID())
      defer { signposter.endInterval(label, id) }
      let begin = ProcessInfo.processInfo.systemUptime
      var values = try await functions[stage]!.run(inputs: inputs)
      timing?(stage, ProcessInfo.processInfo.systemUptime - begin)
      var result = [String: NDArray]()
      let outputNames: [String] =
        switch stage {
        case "text": ["bert", "text"]
        case "prosody": ["f0", "noise"]
        case "acoustic": ["latent"]
        case "vocoder": ["spectrum"]
        default: ["parameters", "burst"]
        }
      for key in outputNames {
        guard let value = values.remove(key)?.ndArray else {
          throw KokoroError.invalidBundle("missing \(key)")
        }
        result[key] = value
      }
      return result
    }
    private func array(_ values: [Float16], _ shape: [Int]) -> NDArray {
      var result = NDArray(shape: shape, scalarType: .float16)
      var view = result.mutableView(as: Float16.self)
      values.withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
      return result
    }
    private func mask(_ count: Int, _ capacity: Int) -> [Float16] {
      (0..<capacity).map { $0 < count ? 1 : 0 }
    }
    private func packed(_ values: [Float], _ channels: Int, _ count: Int, _ capacity: Int)
      -> NDArray
    {
      var output = [Float16](repeating: 0, count: channels * capacity)
      for t in 0..<count {
        for c in 0..<channels { output[c * capacity + t] = Float16(values[t * channels + c]) }
      }
      return array(output, [1, channels, 1, capacity])
    }
    private func channelMajor(
      _ values: [String: NDArray], _ key: String, _ channels: Int, _ frames: Int
    ) throws -> [Float] {
      guard let array = values[key], array.scalarType == .float16, array.shape.count == 4,
        array.shape[0] == 1,
        array.shape[1] == channels, array.shape[2] == 1, frames <= array.shape[3]
      else { throw KokoroError.invalidBundle("invalid \(key) output") }
      let result = array.view(as: Float16.self).withUnsafePointer { p, shape, strides in
        var output = [Float]()
        output.reserveCapacity(channels * frames)
        for c in 0..<channels {
          for t in 0..<frames { output.append(Float(p[c * strides[1] + t * strides[3]])) }
        }
        return output
      }
      guard result.allSatisfy(\.isFinite) else { throw KokoroError.nonfiniteOutput }
      return result
    }
    private func timeMajor(
      _ values: [String: NDArray], _ key: String, _ channels: Int, _ frames: Int
    ) throws -> [Float] {
      let x = try channelMajor(values, key, channels, frames)
      var result = x
      for t in 0..<frames { for c in 0..<channels { result[t * channels + c] = x[c * frames + t] } }
      return result
    }
  }
#endif
