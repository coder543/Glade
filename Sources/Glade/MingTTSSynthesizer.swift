import Foundation

/// Reusable acoustic conditioning from Ming's voice encoder.
public struct MingTTSVoiceConditioning: Sendable {
  public let transcript: String
  public let latents: [Float]
  public init(transcript: String, latents: [Float]) throws {
    guard !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
      !latents.isEmpty, latents.count.isMultiple(of: 64), latents.count <= 256 * 64,
      latents.allSatisfy(\.isFinite)
    else { throw TTSError.invalidRequest("Invalid Ming acoustic voice reference") }
    self.transcript = transcript
    self.latents = latents
  }
}

/// Optional speaker conditioning, independent of the acoustic reference.
/// `.zero` inserts an all-zero projected speaker slot, as in upstream's
/// free-form instruction examples. Ordinary cloning does not require this.
public struct MingTTSSpeakerConditioning: Sendable, Equatable {
  let embedding: [Float]?
  private init() { embedding = nil }
  public static let zero = Self()
  public init(embedding: [Float]) throws {
    guard embedding.count == 192, embedding.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Ming speaker embeddings contain 192 finite values")
    }
    self.embedding = embedding
  }
}

#if canImport(CoreAI)
  import CoreAI
  import STTAccelerate
  import os

  public actor MingTTSSynthesizer: TTSSynthesizing {
    private struct Cache {
      var keys, values: NDArray
      var position = 0
      var retained = 0
    }
    private let bundle: MingTTSModelBundle
    private let prompt: MingTTSPrompt
    private let textProcessor: MingTTSTextProcessor
    private let embeddings: Data
    private let resources: [Float]
    private let compute: MOSSCodecComputePolicy
    private var conditioning: MingTTSVoiceConditioning?
    private let speaker: MingTTSSpeakerConditioning?
    private let task: MingTTSTask
    private var functions: [String: InferenceFunction] = [:]
    private var busy = false
    private let timing: (@Sendable (String, Double) -> Void)?
    private let signposter = OSSignposter(subsystem: "Glade", category: "MingTTS")

    public init(
      bundle: MingTTSModelBundle, task: MingTTSTask = .speech,
      conditioning: MingTTSVoiceConditioning? = nil,
      speaker: MingTTSSpeakerConditioning? = nil,
      computePolicy: MOSSCodecComputePolicy? = nil,
      timing: (@Sendable (String, Double) -> Void)? = nil
    ) throws {
      self.bundle = bundle
      self.task = task
      self.conditioning = conditioning
      self.speaker = speaker
      self.timing = timing
      compute =
        computePolicy
        ?? (bundle.metadata.preferred_compute_unit_kind == "gpu"
          ? .gpu
          : bundle.metadata.preferred_compute_unit_kind == "cpu" ? .cpu : .neuralEngine)
      prompt = try MingTTSPrompt(
        tokenizerData: Data(contentsOf: bundle.directory.appending(path: "tokenizer.json")))
      textProcessor = try MingTTSTextProcessor(
        directory: bundle.directory.appending(path: "frontend"))
      embeddings = try Data(
        contentsOf: bundle.directory.appending(path: "embeddings.f16"), options: .mappedIfSafe)
      resources = try ParakeetFeatures.floats(bundle.directory.appending(path: "resources.f32"))
    }
    public func prepare() async throws {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      try await load(families: ["language", "aggregator", "flow", "codec"])
    }
    public func unload() async throws {
      guard !busy else { throw TTSError.busy }
      functions.removeAll()
    }
    public func setVoiceConditioning(_ conditioning: MingTTSVoiceConditioning?) throws {
      guard !busy else { throw TTSError.busy }
      self.conditioning = conditioning
    }
    /// Encode the acoustic reference once, then reuse the returned conditioning.
    /// The reference transcript is part of Ming's trained zero-shot prompt.
    /// Encoder graphs are released before this method returns.
    public func encodeVoice(
      _ voice: TTSVoiceReference, transcript: String, seed: UInt64 = 1895
    ) async throws -> MingTTSVoiceConditioning {
      try await encodeVoiceReference(voice, transcript: transcript, seed: seed, posteriorNoise: nil)
    }
    private func encodeVoiceReference(
      _ voice: TTSVoiceReference, transcript: String, seed: UInt64,
      posteriorNoise: [Float]?
    ) async throws -> MingTTSVoiceConditioning {
      guard !busy else { throw TTSError.busy }
      guard !transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
        bundle.metadata.assets.contains(where: { $0.family == "encoder" })
      else {
        throw TTSError.invalidRequest(
          "Ming voice conditioning requires its encoder and a reference transcript")
      }
      busy = true
      defer {
        busy = false
        functions = functions.filter { !$0.key.hasPrefix("encoder") }
      }
      let reader = try STTAudioFileReader(url: voice.audioURL, sampleRate: 44100)
      let maximumSamples = 256 * 3528
      guard reader.duration.isFinite, reader.duration > 0,
        reader.duration <= Double(maximumSamples) / 44100
      else {
        throw TTSError.invalidRequest(
          "Ming references must fit its 256-frame acoustic prompt budget")
      }
      var pcm: [Float] = []
      while let piece = try reader.read(seconds: 2) {
        try Task.checkCancellation()
        guard piece.count <= maximumSamples - pcm.count, piece.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Invalid or oversized Ming reference audio")
        }
        pcm += piece
      }
      guard !pcm.isEmpty else { throw TTSError.invalidRequest("Empty Ming reference audio") }
      let padding = (3528 - pcm.count % 3528) % 3528
      pcm.insert(contentsOf: repeatElement(Float(0), count: padding), at: 0)
      let frames = pcm.count / 882
      try await load(families: ["encoder", "encoder-aggregator"])
      var states = (0..<(24 / bundle.metadata.codec_group_layers)).map { _ in
        cache(layers: bundle.metadata.codec_group_layers, capacity: 64)
      }
      var features = [Float](repeating: 0, count: frames * 896)
      for start in stride(from: 0, to: frames, by: 32) {
        let count = min(32, frames - start)
        let first = try projection(
          Array(pcm[start * 882..<(start + count) * 882]),
          name: "audio.encoder.fc1", inputWidth: 882, outputWidth: 896)
        let second = try projection(
          first, name: "audio.encoder.fc2", inputWidth: 896, outputWidth: 896)
        let output = try await runGroups(
          family: "encoder", entry: "main",
          hidden: Self.rows(second, width: 896, positions: 32), count: count, states: &states)
        for t in 0..<count {
          features.replaceSubrange(
            (start + t) * 896..<(start + t + 1) * 896,
            with: Self.vector(output.0, position: t))
        }
      }
      let cls = try resource("audio.encoder.cls_embed")
      guard cls.count == 896 else {
        throw TTSError.invalidRequest("Invalid Ming encoder CLS token")
      }
      var aggregator = [cache(layers: 4, capacity: 64)]
      var means: [Float] = []
      var scales: [Float] = []
      for start in stride(from: 0, to: frames / 4, by: 8) {
        let count = min(8, frames / 4 - start)
        var rows: [Float] = []
        for patch in start..<(start + count) {
          rows += features[patch * 4 * 896..<(patch + 1) * 4 * 896]
          rows += cls
        }
        let output = try await runGroups(
          family: "encoder-aggregator", entry: "main",
          hidden: Self.rows(rows, width: 896, positions: 40), count: count * 5, states: &aggregator)
        let selected = (0..<count).flatMap { Self.vector(output.0, position: $0 * 5 + 4) }
        let distribution = try projection(
          selected, name: "audio.encoder.fc3", inputWidth: 896, outputWidth: 128)
        for patch in 0..<count {
          means += distribution[patch * 128..<patch * 128 + 64]
          scales += distribution[patch * 128 + 64..<(patch + 1) * 128]
        }
      }
      var random = Random(state: seed)
      var latent = means
      if let posteriorNoise {
        guard posteriorNoise.count == latent.count, posteriorNoise.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Invalid Ming posterior noise fixture")
        }
      }
      // Oobleck uses softplus(scale) + 1e-4, not exp(log-variance / 2).
      // Consume channel-major posterior noise like the upstream [1,64,T] tensor.
      for channel in 0..<64 {
        for frame in 0..<(latent.count / 64) {
          let index = frame * 64 + channel
          let scale = scales[index]
          let deviation = (scale > 20 ? scale : log1pf(expf(scale))) + 1e-4
          latent[index] += deviation * (posteriorNoise?[index] ?? random.normal())
        }
      }
      return try MingTTSVoiceConditioning(transcript: transcript, latents: latent)
    }
    package func verifyVoiceEncoder(referenceDirectory: URL) async throws -> Double {
      struct Reference: Decodable {
        struct Tensor: Decodable {
          let path: String
          let shape: [Int]
        }
        let sample_rate, frames: Int
        let transcript, prepared_audio, prepared_audio_sha256: String
        let tensors: [String: Tensor]
      }
      let reference = try JSONDecoder().decode(
        Reference.self,
        from: Data(contentsOf: referenceDirectory.appending(path: "voice-reference.json")))
      guard reference.sample_rate == 44100, (1...256).contains(reference.frames),
        let noise = reference.tensors["noise"], let expected = reference.tensors["latents"],
        noise.shape == [1, reference.frames, 64], expected.shape == noise.shape
      else { throw TTSError.invalidRequest("Invalid Ming voice fixture layout") }
      let voice = try TTSVoiceReference(
        audioURL: referenceDirectory.appending(path: reference.prepared_audio))
      guard try voice.audioFingerprint() == reference.prepared_audio_sha256 else {
        throw TTSError.invalidRequest("Ming voice fixture audio changed")
      }
      let result = try await encodeVoiceReference(
        voice, transcript: reference.transcript, seed: 0,
        posteriorNoise: ParakeetFeatures.floats(referenceDirectory.appending(path: noise.path)))
      return try MingTTSDiagnostics.relativeRMS(
        result.latents,
        ParakeetFeatures.floats(referenceDirectory.appending(path: expected.path)))
    }
    private func load(families: Set<String>) async throws {
      let unit: ComputeUnitKind = compute == .cpu ? .cpu : compute == .gpu ? .gpu : .neuralEngine
      for asset in bundle.metadata.assets
      where families.contains(asset.family ?? asset.name)
        && functions[asset.name + "/" + asset.functions[0].name] == nil
      {
        try Task.checkCancellation()
        let start = ProcessInfo.processInfo.systemUptime
        let loaded = try await CoreAIModelAsset.loadFunctions(
          asset: CoreAIModelAsset.required(in: bundle.directory, named: asset.name),
          options: compute == .cpu
            ? .cpuOnly : SpecializationOptions(preferredComputeUnitKind: unit),
          names: asset.functions.map(\.name), onRetry: { _ in })
        for (entry, function) in loaded { functions[asset.name + "/" + entry] = function }
        timing?("prepare/" + asset.name, ProcessInfo.processInfo.systemUptime - start)
      }
    }
    private func resource(_ name: String) throws -> [Float] {
      guard let tensor = bundle.tensors[name] else {
        throw TTSError.invalidRequest("Missing Ming resource: \(name)")
      }
      return Array(resources[tensor.offset..<(tensor.offset + tensor.count)])
    }
    private func projection(_ input: [Float], name: String, inputWidth: Int, outputWidth: Int)
      throws -> [Float]
    {
      let weight = try resource(name + ".weight")
      let bias =
        bundle.tensors[name + ".bias"] == nil
        ? [Float](repeating: 0, count: outputWidth) : try resource(name + ".bias")
      guard input.count.isMultiple(of: inputWidth), weight.count == inputWidth * outputWidth,
        bias.count == outputWidth
      else { throw TTSError.invalidRequest("Invalid Ming projection") }
      let count = input.count / inputWidth
      var result = [Float](repeating: 0, count: count * outputWidth)
      stt_sgemm(
        false, true, Int32(count), Int32(outputWidth), Int32(inputWidth),
        1, input, Int32(inputWidth), weight, Int32(inputWidth), 0, &result, Int32(outputWidth))
      for row in 0..<count {
        for channel in 0..<outputWidth { result[row * outputWidth + channel] += bias[channel] }
      }
      return result
    }
    private func cache(layers: Int, capacity: Int) -> Cache {
      Cache(
        keys: Self.zeros([1, layers * 128, 1, capacity]),
        values: Self.zeros([1, layers * 128, 1, capacity]))
    }
    private func run(
      _ name: String, entry: String, hidden: NDArray, count: Int, window: Int?,
      state: inout Cache
    ) async throws -> (NDArray, NDArray?) {
      guard let function = functions[name + "/" + entry] else {
        throw TTSError.invalidRequest("Ming graph is not prepared: \(name)/\(entry)")
      }
      let positions = hidden.shape[3]
      let capacity = state.keys.shape[3]
      guard count > 0, count <= positions, count <= capacity,
        window != nil || state.position + count <= capacity
      else {
        throw TTSError.invalidRequest("Ming context capacity exceeded")
      }
      var cos = [Float16](repeating: 0, count: 64 * positions)
      var sin = cos
      for channel in 0..<64 {
        let frequency = pow(1_000_000.0, -Double(channel % 32) / 32)
        for t in 0..<positions {
          let angle = Double(state.position + t) * frequency
          cos[channel * positions + t] = Float16(Foundation.cos(angle))
          sin[channel * positions + t] = Float16(Foundation.sin(angle))
        }
      }
      var mask = [Float16](repeating: -40000, count: (capacity + positions) * positions)
      for key in 0..<(capacity + count) {
        let valid = key >= capacity || key < state.retained
        guard valid else { continue }
        let absolute =
          key >= capacity ? state.position + key - capacity : state.position - state.retained + key
        for query in 0..<positions {
          let distance = state.position + query - absolute
          if distance >= 0 && (window == nil || distance < window!) {
            mask[key * positions + query] = 0
          }
        }
      }
      let started = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval(
        "Transformer", id: signposter.makeSignpostID(),
        "\(name, privacy: .public)/\(entry, privacy: .public)")
      defer { signposter.endInterval("Transformer", interval) }
      var output = try await function.run(inputs: [
        "hidden": hidden, "cos": Self.array(cos, [1, 64, 1, positions]),
        "sin": Self.array(sin, [1, 64, 1, positions]),
        "mask": Self.array(mask, [1, capacity + positions, 1, positions]),
        "keys": state.keys, "values": state.values,
      ])
      guard let hidden = output.remove("hidden")?.ndArray,
        let keys = output.remove("next_keys")?.ndArray,
        let values = output.remove("next_values")?.ndArray,
        hidden.scalarType == .float16, keys.scalarType == .float16, values.scalarType == .float16,
        hidden.shape == [1, 896, 1, positions],
        keys.shape == [1, state.keys.shape[1], 1, positions],
        values.shape == keys.shape
      else {
        throw TTSError.invalidRequest("Missing or incorrectly shaped Ming transformer outputs")
      }
      let extra = output.remove(name.hasPrefix("language") ? "stop_logits" : "spectrum")?.ndArray
      if let extra {
        guard extra.scalarType == .float16,
          extra.shape == [1, name.hasPrefix("language") ? 2 : 3530, 1, positions]
        else {
          throw TTSError.invalidRequest("Incorrectly shaped Ming output projection")
        }
      }
      let drop = max(0, state.retained + count - capacity)
      Self.append(keys, to: &state.keys, retained: state.retained, drop: drop, count: count)
      Self.append(values, to: &state.values, retained: state.retained, drop: drop, count: count)
      state.retained = min(capacity, state.retained + count)
      state.position += count
      timing?(name + "/" + entry, ProcessInfo.processInfo.systemUptime - started)
      return (hidden, extra)
    }
    private func runGroups(
      family: String, entry: String, hidden: NDArray, count: Int,
      states: inout [Cache]
    ) async throws -> (NDArray, NDArray?) {
      // Language graph boundaries carry scaled residuals. Normalize the external
      // embedding once here; intermediate groups already use this representation.
      // The final graph's trained RMS norm returns an ordinary-scale condition.
      let input =
        family == "language"
        ? Self.scaledRows(hidden, by: Float(bundle.metadata.language_hidden_scale)) : hidden
      var result = (input, Optional<NDArray>.none)
      for group in states.indices {
        try Task.checkCancellation()
        result = try await run(
          "\(family)-\(group)", entry: entry, hidden: result.0, count: count,
          window: family == "language" ? nil : 64, state: &states[group])
      }
      return result
    }
    private func aggregate(_ latent: [Float]) async throws -> [Float] {
      guard let function = functions["aggregator/main"] else { throw TTSError.busy }
      let start = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval("Audio aggregator", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Audio aggregator", interval) }
      var output = try await function.run(inputs: [
        "latent": Self.array(latent.map(Float16.init), [1, 64, 1, 1])
      ])
      guard let value = output.remove("hidden")?.ndArray, value.scalarType == .float16,
        value.shape == [1, 896, 1, 1]
      else {
        throw TTSError.invalidRequest("Missing Ming audio embedding")
      }
      timing?("aggregator", ProcessInfo.processInfo.systemUptime - start)
      return Self.vector(value, position: 0)
    }
    private func flow(
      _ condition: [Float], history: [Float], random: inout Random,
      initialNoise: [Float]? = nil
    ) async throws
      -> [Float]
    {
      guard let function = functions["flow/main"] else { throw TTSError.busy }
      let times = try resource("flow.timesteps")
      let features = try resource("flow.time_features")
      var noise = (0..<64).map { _ in random.normal() }
      if let initialNoise { noise = initialNoise }
      // The upstream sampler draws the entire SDE-noise tensor even at zero
      // temperature. Keep this RNG consumption consistent between calls.
      for _ in 0..<(10 * 64) { _ = random.normal() }
      let start = ProcessInfo.processInfo.systemUptime
      let interval = signposter.beginInterval("Flow sampler", id: signposter.makeSignpostID())
      defer { signposter.endInterval("Flow sampler", interval) }
      for step in 0..<10 {
        try Task.checkCancellation()
        var output = try await function.run(inputs: [
          "noise": Self.array(noise.map(Float16.init), [1, 64, 1, 1]),
          "condition": Self.array(condition.map(Float16.init), [1, 896, 1, 1]),
          "history": Self.array(history.map(Float16.init), [1, 64, 1, 1]),
          "time_features": Self.array(
            Array(features[(step * 1024)..<((step + 1) * 1024)]).map(Float16.init), [1, 1024, 1, 1]),
        ])
        guard let velocity = output.remove("velocity")?.ndArray, velocity.scalarType == .float16,
          velocity.shape == [2, 64, 1, 1]
        else {
          throw TTSError.invalidRequest("Missing Ming flow velocity")
        }
        velocity.view(as: Float16.self).withUnsafePointer { values, _, strides in
          for channel in 0..<64 {
            let conditional = Float(values[channel * strides[1]])
            let unconditional = Float(values[strides[0] + channel * strides[1]])
            noise[channel] +=
              (times[step + 1] - times[step]) * (conditional + 2 * (conditional - unconditional))
          }
        }
      }
      guard noise.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Nonfinite Ming flow result")
      }
      timing?("flow", ProcessInfo.processInfo.systemUptime - start)
      return noise
    }
    package func verifySampler() async throws -> Double {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      struct Reference: Decodable {
        struct Tensor: Decodable {
          let path: String
          let shape: [Int]
        }
        let sampler: [String: Tensor]
      }
      let reference = try JSONDecoder().decode(
        Reference.self,
        from: Data(contentsOf: bundle.directory.appending(path: "reference.json")))
      func read(_ name: String, count: Int) throws -> [Float] {
        guard let tensor = reference.sampler[name] else {
          throw TTSError.invalidRequest("Missing Ming sampler fixture")
        }
        let values = try ParakeetFeatures.floats(
          bundle.directory.appending(path: "fixture/" + tensor.path))
        guard values.count == count, values.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Invalid Ming sampler fixture: \(name)")
        }
        return values
      }
      try await load(families: ["flow"])
      var random = Random(state: 42)
      let actual = try await flow(
        read("condition", count: 896), history: read("history", count: 64), random: &random,
        initialNoise: read("noise", count: 64))
      return try MingTTSDiagnostics.relativeRMS(actual, read("expected", count: 64))
    }
    package func verifyCodec(referenceDirectory: URL) async throws -> Double {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      struct Reference: Decodable {
        struct Tensor: Decodable {
          let path: String
          let shape: [Int]
        }
        let codec_fixture: [String: Tensor]
      }
      let reference = try JSONDecoder().decode(
        Reference.self,
        from: Data(contentsOf: referenceDirectory.appending(path: "reference.json")))
      guard let latent = reference.codec_fixture["latents"],
        let wave = reference.codec_fixture["waveform"],
        latent.shape.count == 3, latent.shape[0] == 1, latent.shape[2] == 64,
        (1...512).contains(latent.shape[1])
      else {
        throw TTSError.invalidRequest("Invalid Ming full codec fixture")
      }
      let input = try ParakeetFeatures.floats(referenceDirectory.appending(path: latent.path))
      guard input.count == latent.shape[1] * 64, input.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Invalid Ming codec latent values")
      }
      let expected = try ParakeetFeatures.floats(referenceDirectory.appending(path: wave.path))
      try await load(families: ["codec"])
      return try MingTTSDiagnostics.relativeRMS(try await decode(input), expected)
    }
    package func verifyLanguage(referenceDirectory: URL) async throws -> [String: Double] {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      struct Reference: Decodable {
        struct Tensor: Decodable {
          let path: String
          let shape: [Int]
        }
        struct Prompt: Decodable {
          let ids: [Int]
          let embeddings: Tensor
        }
        struct Step: Decodable { let condition, history, noise, latent: Tensor }
        let prompt: Prompt
        let steps: [Step]
        let stop_head: [String: Tensor]
      }
      let reference = try JSONDecoder().decode(
        Reference.self,
        from: Data(contentsOf: referenceDirectory.appending(path: "language-reference.json")))
      func read(_ tensor: Reference.Tensor, count: Int) throws -> [Float] {
        let values = try ParakeetFeatures.floats(referenceDirectory.appending(path: tensor.path))
        guard values.count == count, values.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Invalid Ming language fixture: \(tensor.path)")
        }
        return values
      }
      let count = reference.prompt.ids.count
      guard count > 0, count + reference.steps.count < 512, !reference.steps.isEmpty,
        reference.prompt.ids.allSatisfy({ (0..<151936).contains($0) }),
        let weight = reference.stop_head["weight"], let bias = reference.stop_head["bias"]
      else {
        throw TTSError.invalidRequest("Invalid Ming language fixture metadata")
      }
      let rows = try read(reference.prompt.embeddings, count: count * 896)
      let tableRows = embeddings.withUnsafeBytes { bytes in
        let table = bytes.bindMemory(to: Float16.self)
        return reference.prompt.ids.flatMap { id in table[id * 896..<(id + 1) * 896].map(Float.init)
        }
      }
      var metrics = ["embedding_relative_rms": try MingTTSDiagnostics.relativeRMS(tableRows, rows)]
      let stopWeight = try read(weight, count: 2 * 896)
      let stopBias = try read(bias, count: 2)
      func stopScores(_ hidden: [Float]) -> [Float] {
        (0..<2).map { output in
          (0..<896).reduce(stopBias[output]) { $0 + hidden[$1] * stopWeight[output * 896 + $1] }
        }
      }
      try await load(families: ["language", "aggregator", "flow"])
      var states = (0..<(24 / bundle.metadata.language_group_layers)).map { _ in
        cache(layers: bundle.metadata.language_group_layers, capacity: 512)
      }
      var hidden: [Float] = []
      var stop: [Float] = []
      for start in stride(from: 0, to: count, by: bundle.metadata.prefill_capacity) {
        let valid = min(bundle.metadata.prefill_capacity, count - start)
        let result = try await runGroups(
          family: "language", entry: "prefill",
          hidden: Self.rows(
            Array(rows[start * 896..<(start + valid) * 896]), width: 896,
            positions: bundle.metadata.prefill_capacity),
          count: valid, states: &states)
        hidden = Self.vector(result.0, position: valid - 1)
        guard let logits = result.1 else {
          throw TTSError.invalidRequest("Missing Ming fixture stop output")
        }
        stop = Self.vector(logits, position: valid - 1)
      }
      var random = Random(state: 42)
      for (index, step) in reference.steps.enumerated() {
        let expected = try read(step.condition, count: 896)
        guard hidden.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Ming language condition is nonfinite at step \(index)")
        }
        metrics["step_\(index)_condition_relative_rms"] = try MingTTSDiagnostics.relativeRMS(
          hidden, expected)
        let actualPower = hidden.reduce(0.0) { $0 + Double($1) * Double($1) }
        let expectedPower = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
        let dot = zip(hidden, expected).reduce(0.0) { $0 + Double($1.0) * Double($1.1) }
        metrics["step_\(index)_condition_rms"] = sqrt(actualPower / Double(hidden.count))
        metrics["step_\(index)_expected_condition_rms"] = sqrt(
          expectedPower / Double(expected.count))
        metrics["step_\(index)_condition_cosine_similarity"] =
          dot / max(1e-30, sqrt(actualPower * expectedPower))
        let expectedStop = stopScores(expected)
        let unquantizedStop = stopScores(hidden)
        metrics["step_\(index)_stop_margin"] = Double(stop[1] - stop[0])
        metrics["step_\(index)_expected_stop_margin"] = Double(expectedStop[1] - expectedStop[0])
        metrics["step_\(index)_unquantized_stop_margin"] = Double(
          unquantizedStop[1] - unquantizedStop[0])
        let sourceLatent = try read(step.latent, count: 64)
        let nativeLatent = try await flow(
          hidden, history: read(step.history, count: 64),
          random: &random, initialNoise: read(step.noise, count: 64))
        guard nativeLatent.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Ming flow output is nonfinite at step \(index)")
        }
        metrics["step_\(index)_latent_relative_rms"] = try MingTTSDiagnostics.relativeRMS(
          nativeLatent, sourceLatent)
        if index + 1 < reference.steps.count {
          let projected = try await aggregate(sourceLatent)
          let result = try await runGroups(
            family: "language", entry: "decode",
            hidden: Self.rows(projected, width: 896, positions: 1), count: 1, states: &states)
          hidden = Self.vector(result.0, position: 0)
          guard let logits = result.1 else {
            throw TTSError.invalidRequest("Missing Ming fixture stop output")
          }
          stop = Self.vector(logits, position: 0)
        }
      }
      return metrics
    }
    private func generate(text: String, language: String?, task: MingTTSTask, seed: UInt64)
      async throws -> [Float]
    {
      let reference = conditioning
      guard reference == nil || self.speaker != .zero else {
        throw TTSError.invalidRequest(
          "Choose acoustic reference conditioning or a zero speaker slot")
      }
      let speaker =
        self.speaker
        ?? (reference == nil && task.usesZeroSpeakerByDefault ? .zero : nil)
      try await load(families: ["language", "aggregator", "flow", "codec"])
      let input = try prompt.input(
        text: text, language: language, task: task,
        speakerCount: speaker == nil ? 0 : 1,
        referenceTranscript: reference?.transcript,
        referenceFrames: (reference?.latents.count ?? 0) / 64)
      let budget = bundle.metadata.context_capacity - input.ids.count
      guard budget >= 5 else {
        throw TTSError.invalidRequest("Ming text and voice reference exceed the context budget")
      }
      var rows = embeddings.withUnsafeBytes { bytes in
        let table = bytes.bindMemory(to: Float16.self)
        return input.ids.flatMap { id in table[(id * 896)..<((id + 1) * 896)].map(Float.init) }
      }
      if let speaker, let position = input.speakerPositions.first {
        let projected =
          try speaker.embedding.map {
            try projection($0, name: "spk_head", inputWidth: 192, outputWidth: 896)
          } ?? [Float](repeating: 0, count: 896)
        rows.replaceSubrange(position * 896..<(position + 1) * 896, with: projected)
      }
      if let reference, let first = input.latentPosition {
        for position in 0..<(reference.latents.count / 64) {
          let projected = try await aggregate(
            Array(reference.latents[position * 64..<(position + 1) * 64]))
          rows.replaceSubrange(
            (first + position) * 896..<(first + position + 1) * 896, with: projected)
        }
      }
      var states = (0..<(24 / bundle.metadata.language_group_layers)).map { _ in
        cache(layers: bundle.metadata.language_group_layers, capacity: 512)
      }
      var hidden: [Float] = []
      var stop: [Float] = []
      for start in stride(from: 0, to: input.ids.count, by: bundle.metadata.prefill_capacity) {
        let count = min(bundle.metadata.prefill_capacity, input.ids.count - start)
        let result = try await runGroups(
          family: "language", entry: "prefill",
          hidden: Self.rows(
            Array(rows[start * 896..<(start + count) * 896]), width: 896,
            positions: bundle.metadata.prefill_capacity),
          count: count, states: &states)
        hidden = Self.vector(result.0, position: count - 1)
        guard let logits = result.1 else {
          throw TTSError.invalidRequest("Missing Ming stop logits")
        }
        stop = Self.vector(logits, position: count - 1)
      }
      var random = Random(state: seed)
      var history =
        reference.map { Array($0.latents.suffix(64)) } ?? [Float](repeating: 0, count: 64)
      var latents: [Float] = []
      var finished = false
      for step in 0..<budget {
        try Task.checkCancellation()
        let latent = try await flow(hidden, history: history, random: &random)
        latents += latent
        guard stop.count == 2, stop.allSatisfy(\.isFinite) else {
          throw TTSError.invalidRequest("Invalid Ming stop prediction")
        }
        if step >= 4 && stop[1] > stop[0] {
          finished = true
          break
        }
        if step + 1 == budget { break }
        let next = try await aggregate(latent)
        let result = try await runGroups(
          family: "language", entry: "decode", hidden: Self.rows(next, width: 896, positions: 1),
          count: 1, states: &states)
        hidden = Self.vector(result.0, position: 0)
        guard let logits = result.1 else {
          throw TTSError.invalidRequest("Missing Ming stop logits")
        }
        stop = Self.vector(logits, position: 0)
        history = latent
      }
      guard finished else {
        throw TTSError.invalidRequest(
          "Ming reached its context limit before finishing; use a shorter text or voice reference")
      }
      return try await decode(latents)
    }
    private func decode(_ latents: [Float]) async throws -> [Float] {
      let projected = try projection(
        latents, name: "audio.decoder.fc1", inputWidth: 64, outputWidth: 896)
      let count = latents.count / 64
      let frames = count * 4
      var states = (0..<(24 / bundle.metadata.codec_group_layers)).map { _ in
        cache(layers: bundle.metadata.codec_group_layers, capacity: 64)
      }
      var spectrum = [Float](repeating: 0, count: frames * 3530)
      for start in stride(from: 0, to: frames, by: bundle.metadata.codec_frame_capacity) {
        try Task.checkCancellation()
        let valid = min(bundle.metadata.codec_frame_capacity, frames - start)
        var rows = [Float](repeating: 0, count: valid * 896)
        for t in 0..<valid {
          let source = max(0, (Float(start + t) + 0.5) / 4 - 0.5)
          let left = min(count - 1, Int(source))
          let right = min(count - 1, left + 1)
          let fraction = source - Float(left)
          for channel in 0..<896 {
            rows[t * 896 + channel] =
              projected[left * 896 + channel] * (1 - fraction) + projected[right * 896 + channel]
              * fraction
          }
        }
        let result = try await runGroups(
          family: "codec", entry: "main",
          hidden: Self.rows(rows, width: 896, positions: bundle.metadata.codec_frame_capacity),
          count: valid, states: &states)
        guard let values = result.1, values.shape[1] == 3530 else {
          throw TTSError.invalidRequest("Missing Ming spectrum")
        }
        values.view(as: Float16.self).withUnsafePointer { values, _, strides in
          for channel in 0..<3530 {
            for t in 0..<valid {
              spectrum[channel * frames + start + t] = Float(
                values[channel * strides[1] + t * strides[3]])
            }
          }
        }
      }
      let started = ProcessInfo.processInfo.systemUptime
      let pcm = try MingTTSSignal().overlap(spectrum: spectrum, frames: frames)
      timing?("istft", ProcessInfo.processInfo.systemUptime - started)
      return MingTTSSignal.trimSilence(pcm)
    }
    public func synthesize(_ request: TTSRequest) async throws -> TTSAudio {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      let (task, units) = try plan(request)
      var pcm: [Float] = []
      for (index, unit) in units.enumerated() {
        pcm += try await generate(
          text: unit, language: request.language, task: task, seed: request.seed &+ UInt64(index))
      }
      return TTSAudio(pcm: pcm, sampleRate: 44100)
    }
    private func plan(_ request: TTSRequest) throws -> (MingTTSTask, [String]) {
      guard case .text(let text) = request.input, request.speed == 1 else {
        throw TTSError.unsupportedInput(
          "Ming takes ordinary text; use its native attribute task to control speaking speed")
      }
      let task = try self.task.resolving(voice: request.voice)
      if case .voice(let id) = task, !bundle.voices.contains(where: { $0.id == id }) {
        throw TTSError.invalidRequest("Unknown Ming built-in voice: \(id)")
      }
      let language: String? = if case .dialect = task { nil } else { request.language }
      return (task, try textProcessor.fragments(text, task: task, language: language))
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
    private static func rows(_ input: [Float], width: Int, positions: Int) -> NDArray {
      var result = [Float16](repeating: 0, count: width * positions)
      for t in 0..<(input.count / width) {
        for channel in 0..<width {
          result[channel * positions + t] = Float16(input[t * width + channel])
        }
      }
      return array(result, [1, width, 1, positions])
    }
    private static func vector(_ source: NDArray, position: Int) -> [Float] {
      source.view(as: Float16.self).withUnsafePointer { values, shape, strides in
        (0..<shape[1]).map { Float(values[$0 * strides[1] + position * strides[3]]) }
      }
    }
    private static func scaledRows(_ source: NDArray, by scale: Float) -> NDArray {
      let positions = source.shape[3]
      let values = source.view(as: Float16.self).withUnsafePointer { input, shape, strides in
        (0..<shape[1]).flatMap { channel in
          (0..<positions).map { t in
            Float16(Float(input[channel * strides[1] + t * strides[3]]) * scale)
          }
        }
      }
      return array(values, source.shape)
    }
    private static func append(
      _ source: NDArray, to destination: inout NDArray, retained: Int, drop: Int, count: Int
    ) {
      source.view(as: Float16.self).withUnsafePointer { values, shape, strides in
        destination.mutableView(as: Float16.self).withUnsafeMutablePointer {
          output, _, outStrides in
          for channel in 0..<shape[1] {
            for t in 0..<(retained - drop) where drop > 0 {
              output[channel * outStrides[1] + t * outStrides[3]] =
                output[channel * outStrides[1] + (t + drop) * outStrides[3]]
            }
            for t in 0..<count {
              output[channel * outStrides[1] + (retained - drop + t) * outStrides[3]] =
                values[channel * strides[1] + t * strides[3]]
            }
          }
        }
      }
    }
    private struct Random {
      var state: UInt64
      mutating func uniform() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return (Double(state >> 11) + 0.5) / 9_007_199_254_740_992
      }
      mutating func normal() -> Float {
        Float(sqrt(-2 * log(uniform())) * cos(2 * Double.pi * uniform()))
      }
    }
  }

  extension MingTTSSynthesizer: TTSNativeSessionBackend, TTSLanguageResolving,
    TTSSourceAlignmentResolving
  {
    package func sourceAlignmentUnavailableReason(for request: TTSRequest) throws -> String? {
      let (_, fragments) = try plan(request)
      let spoken = fragments.map { fragment in
        MingTTSTextProcessor.tags.reduce(fragment) {
          $0.replacingOccurrences(of: $1, with: " ")
        }
      }
      return TTSWordAlignment.sourceMappingUnavailableReason(
        sourceText: request.alignmentText, spokenFragments: spoken)
    }
    package func resolvedLanguage(for request: TTSRequest) throws -> String {
      if case .dialect = request.voice.map(MingTTSTask.voice) ?? task { return "Chinese" }
      if let language = try MingTTSPrompt.language(request.language) { return language }
      guard case .text(let text) = request.input else {
        throw TTSError.unsupportedInput("Ming accepts ordinary text")
      }
      return MingText.isChinese(text) ? "Chinese" : "English"
    }
    package var synthesisCapabilities: TTSSynthesisCapabilities {
      TTSSynthesisCapabilities(incrementalAudio: true)
    }
    package func runOffline(
      _ requests: [TTSRequest], execution: TTSExecutionPolicy, delivery: TTSAudioDelivery,
      receive: @escaping @Sendable (TTSOutputChunk) async throws -> Void
    ) async throws {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      for (index, request) in requests.enumerated() {
        try Task.checkCancellation()
        let (task, fragments) = try plan(request)
        for (part, text) in fragments.enumerated() {
          let pcm = try await generate(
            text: text, language: request.language, task: task, seed: request.seed &+ UInt64(part))
          if execution.isPhased { functions.removeAll() }
          try await receive(
            TTSOutputChunk(
              order: [index, part], input: .text(text), audio: TTSAudio(pcm: pcm, sampleRate: 44100)
            ))
        }
      }
    }
    package func runOnline(
      _ requests: [TTSRequest], execution: TTSExecutionPolicy, options: TTSOnlineOptions,
      buffer: TTSPlaybackBuffer,
      receive: @escaping @Sendable (TTSStreamPacket) async throws -> Void
    ) async throws {
      guard !busy else { throw TTSError.busy }
      busy = true
      defer { busy = false }
      if await buffer.usesAdaptivePolicy {
        try await load(families: ["language", "aggregator", "flow", "codec"])
        await buffer.productionStarted()
      }
      for (index, request) in requests.enumerated() {
        let (task, fragments) = try plan(request)
        for (part, text) in fragments.enumerated() {
          try Task.checkCancellation()
          if !(await buffer.canAdmit) { try await buffer.waitForDemand() }
          if await buffer.usesAdaptivePolicy { await buffer.productionStarted() }
          let pcm = try await generate(
            text: text, language: request.language, task: task, seed: request.seed &+ UInt64(part))
          if execution.isPhased { functions.removeAll() }
          try await receive(
            TTSStreamPacket(
              requestIndex: index, audio: TTSAudio(pcm: pcm, sampleRate: 44100)))
          // The complete native utterance is stable and seekable. Wait for
          // playback demand before admitting another fragment of a long input.
          await buffer.completedUnit()
        }
      }
    }
  }
#endif
