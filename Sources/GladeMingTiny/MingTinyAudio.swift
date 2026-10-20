import CoreAI
import Foundation
import Glade
import STTAccelerate
import os

/// Audio networks are isolated from the MLX language state. Only ordinary CPU
/// arrays cross the actor boundary; Core AI functions and caches stay here.
package actor MingTinyAudio {
  package struct Posterior: Sendable {
    package let means, deviations: [Float]
    package var frames: Int { means.count / 64 }

    package func sample(noise: [Float]) throws -> [Float] {
      guard noise.count == means.count, noise.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Invalid Ming Tiny posterior noise")
      }
      let result = zip(zip(means, deviations), noise).map { pair, noise in
        pair.0 + pair.1 * MingTinyAudio.bfloat16(noise)
      }
      guard result.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Nonfinite Ming Tiny reference latents")
      }
      return result
    }
  }
  private struct Cache {
    var keys, values: NDArray
    var retained = 0
    var position = 0
    init(layers: Int) {
      keys = MingTinyAudio.zeros([1, layers * 128, 1, 64])
      values = MingTinyAudio.zeros([1, layers * 128, 1, 64])
    }
  }
  private let bundle: MingTinyAudioBundle
  private let compute: MOSSCodecComputePolicy
  private let resources: [Float]
  private var functions: [String: InferenceFunction] = [:]
  private var busy = false
  private let timing: (@Sendable (String, Double) -> Void)?
  private let signposter = OSSignposter(subsystem: "Glade", category: "MingTinyAudio")

  package init(
    bundle: MingTinyAudioBundle, compute: MOSSCodecComputePolicy? = nil,
    timing: (@Sendable (String, Double) -> Void)? = nil
  ) throws {
    self.bundle = bundle
    self.compute =
      compute
      ?? (bundle.metadata.preferred_compute_unit_kind == "gpu"
        ? .gpu
        : bundle.metadata.preferred_compute_unit_kind == "cpu" ? .cpu : .neuralEngine)
    self.timing = timing
    let data = try Data(contentsOf: bundle.resourcesURL, options: .mappedIfSafe)
    resources = data.withUnsafeBytes { raw in
      stride(from: 0, to: raw.count, by: 4).map {
        raw.loadUnaligned(fromByteOffset: $0, as: Float.self)
      }
    }
    guard resources.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Nonfinite Ming Tiny audio resources")
    }
    guard let schedule = bundle.tensors["flow.timesteps"] else {
      throw TTSError.invalidRequest("Missing Ming Tiny flow schedule")
    }
    let times = Array(resources[schedule.offset..<(schedule.offset + schedule.count)])
    guard times.count == 11, times.first == 0, times.last == 1,
      zip(times, times.dropFirst()).allSatisfy({ $0 < $1 })
    else { throw TTSError.invalidRequest("Invalid Ming Tiny flow schedule") }
  }

  package func prepare(includeCodec: Bool = true) async throws {
    guard !busy else { throw TTSError.busy }
    busy = true
    defer { busy = false }
    if !includeCodec { functions = functions.filter { !$0.key.hasPrefix("codec-") } }
    try await load(includeCodec ? ["aggregator", "flow", "codec"] : ["aggregator", "flow"])
  }

  package func unload() throws {
    guard !busy else { throw TTSError.busy }
    functions.removeAll()
  }

  package func projectSpeaker(_ embedding: [Float]) throws -> [Float] {
    guard !busy, embedding.count == 192, embedding.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Invalid Ming Tiny speaker embedding")
    }
    return try projection(embedding, name: "spk_head", inputWidth: 192, outputWidth: 1536)
  }

  package func stopProbability(_ hidden: [Float]) throws -> Float {
    guard !busy, hidden.count == 1536, hidden.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Invalid Ming Tiny stop condition")
    }
    let logits = try projection(hidden, name: "stop_head", inputWidth: 1536, outputWidth: 2)
    return try Self.probability(logits: logits)
  }

  static func probability(logits: [Float]) throws -> Float {
    guard logits.count == 2, logits.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Invalid Ming Tiny stop logits")
    }
    // The affine result is BF16, but the original CUDA autocast softmax runs
    // in FP32. Rounding this probability can change a strict > 0.5 decision.
    return 1 / (1 + expf(logits[0] - logits[1]))
  }

  package func aggregate(_ latents: [Float]) async throws -> [Float] {
    guard !busy else { throw TTSError.busy }
    guard !latents.isEmpty, latents.count.isMultiple(of: 64), latents.count <= 4096 * 64,
      latents.allSatisfy(\.isFinite)
    else { throw TTSError.invalidRequest("Invalid Ming Tiny acoustic prompt") }
    busy = true
    defer { busy = false }
    try await load(["aggregator"])
    let start = ProcessInfo.processInfo.systemUptime
    var result: [Float] = []
    result.reserveCapacity(latents.count / 64 * 1536)
    for offset in stride(from: 0, to: latents.count, by: 64) {
      try Task.checkCancellation()
      let output = try await execute(
        "aggregator",
        inputs: [
          "latent": Self.array(Array(latents[offset..<(offset + 64)]), [1, 64, 1, 1])
        ])
      result += Self.vector(output["hidden"]!, position: 0)
    }
    timing?("aggregator", ProcessInfo.processInfo.systemUptime - start)
    return result
  }

  package func sample(condition: [Float], history: [Float], initialNoise: [Float]) async throws
    -> [Float]
  {
    guard !busy else { throw TTSError.busy }
    guard condition.count == 1536, history.count == 64, initialNoise.count == 64,
      (condition + history + initialNoise).allSatisfy(\.isFinite)
    else { throw TTSError.invalidRequest("Invalid Ming Tiny flow input") }
    busy = true
    defer { busy = false }
    try await load(["flow"])
    let times = try resource("flow.timesteps")
    let features = try resource("flow.time_features")
    let started = ProcessInfo.processInfo.systemUptime
    let interval = signposter.beginInterval("Flow sampler", id: signposter.makeSignpostID())
    defer { signposter.endInterval("Flow sampler", interval) }
    var noise = initialNoise
    for step in 0..<10 {
      try Task.checkCancellation()
      let output = try await execute(
        "flow",
        inputs: [
          "noise": Self.array(noise, [1, 64, 1, 1]),
          "history": Self.array(history, [1, 64, 1, 1]),
          "condition": Self.array(condition, [1, 1536, 1, 1]),
          "time_features": Self.array(
            Array(features[step * 1024..<(step + 1) * 1024]), [1, 1024, 1, 1]),
        ])
      let velocity = output["velocity"]!
      velocity.view(as: Float16.self).withUnsafePointer { values, _, strides in
        for channel in 0..<64 {
          let conditional = Float(values[channel * strides[1]])
          let unconditional = Float(values[strides[0] + channel * strides[1]])
          noise[channel] = Self.euler(
            state: noise[channel], conditional: conditional, unconditional: unconditional,
            delta: times[step + 1] - times[step])
        }
      }
    }
    guard noise.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Nonfinite Ming Tiny flow result")
    }
    timing?("flow", ProcessInfo.processInfo.systemUptime - started)
    return noise
  }

  /// PCM has already been downmixed/resampled using the native reference path.
  /// Retain the posterior instead of freezing one draw. Reference encoding is
  /// reusable while every request keeps its own seeded sampling stream.
  package func encode(pcm: [Float]) async throws -> Posterior {
    guard !busy else { throw TTSError.busy }
    guard !pcm.isEmpty, pcm.count <= 4096 * 3528, pcm.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Ming Tiny acoustic reference exceeds its context budget")
    }
    let latentCount = (pcm.count + 3527) / 3528
    busy = true
    defer {
      busy = false
      functions = functions.filter { !$0.key.hasPrefix("encoder") }
    }
    var waveform = pcm
    waveform += repeatElement(Float(0), count: latentCount * 3528 - waveform.count)
    let frames = latentCount * 4
    try await load(["encoder", "encoder-aggregator"])
    var states = [Cache(layers: 12), Cache(layers: 12)]
    var features = [Float](repeating: 0, count: frames * 896)
    for start in stride(from: 0, to: frames, by: 32) {
      try Task.checkCancellation()
      let count = min(32, frames - start)
      let first = try projection(
        Array(waveform[start * 882..<(start + count) * 882]),
        name: "audio.encoder.fc1", inputWidth: 882, outputWidth: 896)
      let second = try projection(
        first, name: "audio.encoder.fc2", inputWidth: 896, outputWidth: 896)
      let output = try await groups(
        "encoder", hidden: Self.rows(second, width: 896, positions: 32),
        count: count, states: &states)
      for t in 0..<count {
        features.replaceSubrange(
          (start + t) * 896..<(start + t + 1) * 896,
          with: Self.vector(output.hidden, position: t))
      }
    }
    let cls = try resource("audio.encoder.cls_embed")
    var aggregation = [Cache(layers: 4)]
    var means: [Float] = []
    var scales: [Float] = []
    for start in stride(from: 0, to: latentCount, by: 8) {
      try Task.checkCancellation()
      let count = min(8, latentCount - start)
      var rows: [Float] = []
      for patch in start..<(start + count) {
        rows += features[patch * 4 * 896..<(patch + 1) * 4 * 896]
        rows += cls
      }
      let output = try await groups(
        "encoder-aggregator", hidden: Self.rows(rows, width: 896, positions: 40),
        count: count * 5, states: &aggregation)
      let selected = (0..<count).flatMap { Self.vector(output.hidden, position: $0 * 5 + 4) }
      let distribution = try projection(
        selected, name: "audio.encoder.fc3", inputWidth: 896, outputWidth: 128)
      for patch in 0..<count {
        means += distribution[patch * 128..<patch * 128 + 64]
        scales += distribution[patch * 128 + 64..<(patch + 1) * 128]
      }
    }
    let deviations = scales.map { scale in
      (scale > 20 ? scale : log1pf(expf(scale))) + 1e-4
    }
    guard means.allSatisfy(\.isFinite), deviations.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Nonfinite Ming Tiny reference posterior")
    }
    return Posterior(means: means, deviations: deviations)
  }

  package func decode(_ latents: [Float], releaseGenerationNetworks: Bool = false) async throws
    -> [Float]
  {
    try await decodeWithSpectrum(latents, releaseGenerationNetworks: releaseGenerationNetworks).pcm
  }

  package struct DecodedAudio: Sendable {
    package let pcm, spectrum: [Float]
    package let frames: Int
  }

  /// Retains the codec spectrum for numerical qualification without decoding twice.
  package func decodeWithSpectrum(
    _ latents: [Float], releaseGenerationNetworks: Bool = false
  ) async throws -> DecodedAudio {
    guard !busy else { throw TTSError.busy }
    guard !latents.isEmpty, latents.count.isMultiple(of: 64), latents.count <= 600 * 64,
      latents.allSatisfy(\.isFinite)
    else { throw TTSError.invalidRequest("Invalid Ming Tiny generated latents") }
    busy = true
    defer { busy = false }
    if releaseGenerationNetworks {
      functions.removeValue(forKey: "aggregator")
      functions.removeValue(forKey: "flow")
    }
    try await load(["codec"])
    let projected = try projection(
      latents, name: "audio.decoder.fc1", inputWidth: 64, outputWidth: 896)
    let count = latents.count / 64
    let frames = count * 4
    var states = [Cache(layers: 12), Cache(layers: 12)]
    var spectrum = [Float](repeating: 0, count: frames * 3530)
    for start in stride(from: 0, to: frames, by: 32) {
      try Task.checkCancellation()
      let valid = min(32, frames - start)
      var rows = [Float](repeating: 0, count: valid * 896)
      for t in 0..<valid {
        let source = max(0, (Float(start + t) + 0.5) / 4 - 0.5)
        let left = min(count - 1, Int(source))
        let right = min(count - 1, left + 1)
        let fraction = source - Float(left)
        for channel in 0..<896 {
          rows[t * 896 + channel] =
            projected[left * 896 + channel] * (1 - fraction)
            + projected[right * 896 + channel] * fraction
        }
      }
      let result = try await groups(
        "codec", hidden: Self.rows(rows, width: 896, positions: 32),
        count: valid, states: &states)
      guard let values = result.spectrum else {
        throw TTSError.invalidRequest("Missing Ming Tiny spectrum")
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
    let start = ProcessInfo.processInfo.systemUptime
    let pcm = try MingTTSSignal(
      window: resource(bundle.metadata.codec_window_resource), spectrumPrecision: .bfloat16
    ).overlap(spectrum: spectrum, frames: frames)
    timing?("istft", ProcessInfo.processInfo.systemUptime - start)
    return DecodedAudio(pcm: pcm, spectrum: spectrum, frames: frames)
  }

  private func load(_ families: Set<String>) async throws {
    for asset in bundle.metadata.assets
    where families.contains(asset.family ?? asset.name) && functions[asset.name] == nil {
      try Task.checkCancellation()
      let unit: ComputeUnitKind = compute == .cpu ? .cpu : compute == .gpu ? .gpu : .neuralEngine
      let start = ProcessInfo.processInfo.systemUptime
      let loaded = try await CoreAIModelAsset.loadFunctions(
        asset: CoreAIModelAsset.required(in: bundle.directory, named: asset.name),
        options: compute == .cpu ? .cpuOnly : SpecializationOptions(preferredComputeUnitKind: unit),
        names: ["main"], onRetry: { _ in })
      guard let function = loaded["main"] else {
        throw TTSError.invalidRequest("Missing Ming Tiny entrypoint")
      }
      functions[asset.name] = function
      timing?("prepare/" + asset.name, ProcessInfo.processInfo.systemUptime - start)
    }
  }

  private func execute(_ name: String, inputs: [String: NDArray]) async throws -> [String: NDArray]
  {
    guard let function = functions[name],
      let contract = bundle.metadata.assets.first(where: { $0.name == name })?.functions.first,
      Set(inputs.keys) == Set(contract.inputs.keys),
      inputs.allSatisfy({
        $0.value.shape == contract.inputs[$0.key] && $0.value.scalarType == .float16
          && Self.isFinite($0.value)
      })
    else { throw TTSError.invalidRequest("Invalid or unprepared Ming Tiny graph: \(name)") }
    let interval = signposter.beginInterval(
      "Audio graph", id: signposter.makeSignpostID(), "\(name, privacy: .public)")
    defer { signposter.endInterval("Audio graph", interval) }
    var raw = try await function.run(inputs: inputs)
    var result: [String: NDArray] = [:]
    for (key, shape) in contract.output_shapes {
      guard let value = raw.remove(key)?.ndArray, value.shape == shape, value.scalarType == .float16
      else { throw TTSError.invalidRequest("Invalid Ming Tiny graph output: \(name)/\(key)") }
      guard Self.isFinite(value) else {
        throw TTSError.invalidRequest("Nonfinite Ming Tiny graph output: \(name)/\(key)")
      }
      result[key] = value
    }
    return result
  }

  private func groups(_ family: String, hidden: NDArray, count: Int, states: inout [Cache])
    async throws -> (hidden: NDArray, spectrum: NDArray?)
  {
    var result = (hidden, Optional<NDArray>.none)
    for group in states.indices {
      try Task.checkCancellation()
      result = try await transformer(
        "\(family)-\(group)", hidden: result.0, count: count, state: &states[group])
    }
    return result
  }

  private func transformer(_ name: String, hidden: NDArray, count: Int, state: inout Cache)
    async throws -> (NDArray, NDArray?)
  {
    let positions = hidden.shape[3]
    guard (1...positions).contains(count), count <= 64 else {
      throw TTSError.invalidRequest("Invalid Ming Tiny transformer chunk")
    }
    var cos = [Float](repeating: 0, count: 64 * positions)
    var sin = cos
    for channel in 0..<64 {
      let frequency = pow(1_000_000.0, -Double(channel % 32) / 32)
      for t in 0..<positions {
        let angle = Double(state.position + t) * frequency
        cos[channel * positions + t] = Float(Foundation.cos(angle))
        sin[channel * positions + t] = Float(Foundation.sin(angle))
      }
    }
    var mask = [Float](repeating: -40000, count: (64 + positions) * positions)
    for key in 0..<(64 + count) where key >= 64 || key < state.retained {
      let absolute = key >= 64 ? state.position + key - 64 : state.position - state.retained + key
      for query in 0..<positions {
        let distance = state.position + query - absolute
        if distance >= 0 && distance < 64 { mask[key * positions + query] = 0 }
      }
    }
    let start = ProcessInfo.processInfo.systemUptime
    let output = try await execute(
      name,
      inputs: [
        "hidden": hidden, "cos": Self.array(cos, [1, 64, 1, positions]),
        "sin": Self.array(sin, [1, 64, 1, positions]),
        "mask": Self.array(mask, [1, 64 + positions, 1, positions]),
        "keys": state.keys, "values": state.values,
      ])
    let drop = max(0, state.retained + count - 64)
    Self.append(
      output["next_keys"]!, to: &state.keys, retained: state.retained, drop: drop, count: count)
    Self.append(
      output["next_values"]!, to: &state.values, retained: state.retained, drop: drop, count: count)
    state.retained = min(64, state.retained + count)
    state.position += count
    timing?(name, ProcessInfo.processInfo.systemUptime - start)
    return (output["hidden"]!, output["spectrum"])
  }

  private func resource(_ name: String) throws -> [Float] {
    guard let tensor = bundle.tensors[name] else {
      throw TTSError.invalidRequest("Missing Ming Tiny resource: \(name)")
    }
    return Array(resources[tensor.offset..<(tensor.offset + tensor.count)])
  }

  private func projection(_ input: [Float], name: String, inputWidth: Int, outputWidth: Int) throws
    -> [Float]
  {
    let weight = try resource(name + ".weight").map(Self.bfloat16)
    let bias =
      bundle.tensors[name + ".bias"] == nil
      ? [Float](repeating: 0, count: outputWidth)
      : try resource(name + ".bias").map(Self.bfloat16)
    guard !input.isEmpty, input.count.isMultiple(of: inputWidth),
      weight.count == inputWidth * outputWidth, bias.count == outputWidth
    else {
      throw TTSError.invalidRequest("Invalid Ming Tiny projection")
    }
    let count = input.count / inputWidth
    let roundedInput = input.map(Self.bfloat16)
    var result = [Float](repeating: 0, count: count * outputWidth)
    stt_sgemm(
      false, true, Int32(count), Int32(outputWidth), Int32(inputWidth),
      1, roundedInput, Int32(inputWidth), weight, Int32(inputWidth), 0, &result, Int32(outputWidth))
    for row in 0..<count {
      for channel in 0..<outputWidth {
        result[row * outputWidth + channel] = Self.bfloat16(
          result[row * outputWidth + channel] + bias[channel])
      }
    }
    guard result.allSatisfy(\.isFinite) else {
      throw TTSError.invalidRequest("Nonfinite Ming Tiny projection")
    }
    return result
  }

  private static func bfloat16(_ value: Float) -> Float {
    let bits = value.bitPattern
    return Float(bitPattern: (bits &+ 0x7fff &+ ((bits >> 16) & 1)) & 0xffff_0000)
  }
  static func euler(state: Float, conditional: Float, unconditional: Float, delta: Float) -> Float {
    // Source CUDA autocast keeps the trajectory/noise FP32 while the raw
    // velocity, CFG operations and dt product are BF16. A Float32 scalar dt
    // is converted to the vector dtype by PyTorch's scalar-promotion rules.
    let c = bfloat16(conditional)
    let u = bfloat16(unconditional)
    let guidance = bfloat16(u + bfloat16(2 * bfloat16(c - u)))
    return state + bfloat16(bfloat16(delta) * guidance)
  }
  private static func isFinite(_ value: NDArray) -> Bool {
    value.view(as: Float16.self).withUnsafePointer { pointer, dimensions, strides in
      for batch in 0..<dimensions[0] {
        for channel in 0..<dimensions[1] {
          for t in 0..<dimensions[3] {
            if !pointer[batch * strides[0] + channel * strides[1] + t * strides[3]].isFinite {
              return false
            }
          }
        }
      }
      return true
    }
  }
  private static func array(_ values: [Float], _ shape: [Int]) -> NDArray {
    var result = NDArray(shape: shape, scalarType: .float16)
    var view = result.mutableView(as: Float16.self)
    values.map(Float16.init).withUnsafeBufferPointer { view.copyElements(fromContentsOf: $0) }
    return result
  }
  private static func zeros(_ shape: [Int]) -> NDArray {
    array([Float](repeating: 0, count: shape.reduce(1, *)), shape)
  }
  private static func rows(_ values: [Float], width: Int, positions: Int) -> NDArray {
    var result = [Float](repeating: 0, count: width * positions)
    for t in 0..<(values.count / width) {
      for channel in 0..<width { result[channel * positions + t] = values[t * width + channel] }
    }
    return array(result, [1, width, 1, positions])
  }
  private static func vector(_ value: NDArray, position: Int) -> [Float] {
    value.view(as: Float16.self).withUnsafePointer { input, shape, strides in
      (0..<shape[1]).map { Float(input[$0 * strides[1] + position * strides[3]]) }
    }
  }
  private static func append(
    _ source: NDArray, to destination: inout NDArray,
    retained: Int, drop: Int, count: Int
  ) {
    source.view(as: Float16.self).withUnsafePointer { values, shape, strides in
      destination.mutableView(as: Float16.self).withUnsafeMutablePointer { output, _, outStrides in
        for channel in 0..<shape[1] {
          if drop > 0 {
            for t in 0..<(retained - drop) {
              output[channel * outStrides[1] + t * outStrides[3]] =
                output[channel * outStrides[1] + (t + drop) * outStrides[3]]
            }
          }
          for t in 0..<count {
            output[channel * outStrides[1] + (retained - drop + t) * outStrides[3]] =
              values[channel * strides[1] + t * strides[3]]
          }
        }
      }
    }
  }
}
