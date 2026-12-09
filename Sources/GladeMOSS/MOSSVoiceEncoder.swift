import Foundation
import Glade
import MLX
import MLXNN

public struct MOSSVoiceConditioning: Sendable {
  public let voice: TTSVoiceReference
  public let audioCodes: [Int32]
  public let codecRevision: String
  public let audioSeconds: Double
  public init(
    voice: TTSVoiceReference, audioCodes: [Int32], codecRevision: String, audioSeconds: Double
  ) throws {
    guard !audioCodes.isEmpty, audioCodes.count.isMultiple(of: 32),
      audioCodes.count <= 32 * 125 * 60,
      audioCodes.allSatisfy({ (0..<1024).contains($0) }),
      codecRevision.count == 40, codecRevision.allSatisfy(\.isHexDigit),
      audioSeconds.isFinite, (0.08...600).contains(audioSeconds)
    else {
      throw MOSSError.invalidBundle("Invalid encoded voice conditioning")
    }
    self.voice = voice
    self.audioCodes = audioCodes
    self.codecRevision = codecRevision
    self.audioSeconds = audioSeconds
  }
}

/// Import a voice before loading the large language model. The original FP32
/// encoder is loaded for this operation and released afterwards. Applications
/// can provide their own cache directory to reuse the resulting discrete codes.
public actor MOSSVoiceEncoder {
  private let encoderDirectory, codecDirectory: URL
  package private(set) var diagnosticLatents: [Float]?
  package func captureDiagnostics() { diagnosticLatents = [] }
  private struct Cache: Codable {
    let schemaVersion: Int
    let audioFingerprint, codecRevision: String
    let audioSeconds: Double
    let codes: [Int32]
  }
  public init(encoderDirectory: URL, codecDirectory: URL) {
    self.encoderDirectory = encoderDirectory
    self.codecDirectory = codecDirectory
  }
  @available(*, deprecated, message: "Use encodeVoice(_:cacheDirectory:) — this encodes a voice reference; it is not lifecycle preparation")
  public func prepare(_ voice: TTSVoiceReference, cacheDirectory: URL? = nil) throws
    -> MOSSVoiceConditioning
  {
    try encodeVoice(voice, cacheDirectory: cacheDirectory)
  }

  public func encodeVoice(_ voice: TTSVoiceReference, cacheDirectory: URL? = nil) throws
    -> MOSSVoiceConditioning
  {
    let metadata = try JSONDecoder().decode(
      MOSSReferenceNetwork.Metadata.self,
      from: Data(contentsOf: encoderDirectory.appending(path: "metadata.json")))
    guard metadata.source_revision.count == 40, metadata.source_revision.allSatisfy(\.isHexDigit)
    else {
      throw MOSSError.invalidBundle("invalid voice encoder revision")
    }
    let codec =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: codecDirectory.appending(path: "metadata.json"))) as? [String: Any]
    guard codec?["revision"] as? String == metadata.source_revision else {
      throw MOSSError.invalidBundle("voice encoder and codec revisions differ")
    }
    let fingerprint = try voice.audioFingerprint()
    let cacheURL = cacheDirectory?.appending(
      path: "moss-normalized-v1-\(metadata.source_revision)-\(fingerprint).json")
    if let cacheURL, FileManager.default.fileExists(atPath: cacheURL.path) {
      let stored = try JSONDecoder().decode(Cache.self, from: Data(contentsOf: cacheURL))
      guard stored.schemaVersion == 1, stored.audioFingerprint == fingerprint,
        stored.codecRevision == metadata.source_revision, !stored.codes.isEmpty,
        stored.codes.count.isMultiple(of: 32), stored.codes.allSatisfy({ (0..<1024).contains($0) })
      else {
        throw MOSSError.invalidBundle("invalid cached voice encoding")
      }
      return try MOSSVoiceConditioning(
        voice: voice, audioCodes: stored.codes,
        codecRevision: stored.codecRevision, audioSeconds: stored.audioSeconds)
    }
    // The official processor applies a whole-reference RMS gain, limited to
    // ±3 dB around a -20 dBFS target. Read twice to keep audio buffers bounded.
    let meter = try STTAudioFileReader(url: voice.audioURL, sampleRate: 24000)
    var energy = 0.0
    var samples = 0
    while let audio = try meter.read(seconds: 5.12) {
      try Task.checkCancellation()
      guard audio.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Nonfinite voice reference")
      }
      energy += audio.reduce(0.0) { $0 + Double($1) * Double($1) }
      samples += audio.count
    }
    guard samples > 0 else { throw TTSError.invalidRequest("Empty voice reference") }
    let decibels = 10 * log10(energy / Double(samples) + 1e-9)
    let gain = Float(pow(10, min(3, max(-3, -20 - decibels)) / 20))
    let reader = try STTAudioFileReader(url: voice.audioURL, sampleRate: 24000)
    let quantizer = try MOSSReferenceQuantizer(codecDirectory: codecDirectory)
    var network: MOSSReferenceNetwork? = try MOSSBackend.perform("Loading voice encoder") {
      try MOSSReferenceNetwork(directory: encoderDirectory)
    }
    defer {
      network = nil
      Memory.clearCache()
    }
    var codes: [Int32] = []
    var pending: [Float] = []
    func encode(_ audio: [Float]) throws {
      try Task.checkCancellation()
      let frames = audio.count / 1920
      guard frames > 0 else { return }
      let latent = try MOSSBackend.perform("Encoding voice reference") {
        network!.encode(audio).transposed(1, 0).asArray(Float.self)
      }
      let valid = latent.count / 768
      let cropped = (0..<768).flatMap { c in Array(latent[c * valid..<c * valid + frames]) }
      codes.append(contentsOf: try quantizer.encode(latent: cropped, frames: frames))
      if let previous = diagnosticLatents {
        let past = previous.count / 768
        var combined: [Float] = []
        combined.reserveCapacity(previous.count + cropped.count)
        for c in 0..<768 {
          combined.append(contentsOf: previous[(c * past)..<((c + 1) * past)])
          combined.append(contentsOf: cropped[(c * frames)..<((c + 1) * frames)])
        }
        diagnosticLatents = combined
      }
    }
    while let audio = try reader.read(seconds: 5.12) {
      pending.append(contentsOf: audio.map { $0 * gain })
      while pending.count >= 122880 {
        try encode(Array(pending.prefix(122880)))
        pending.removeFirst(122880)
      }
    }
    try encode(pending)
    network = nil
    Memory.clearCache()
    guard !codes.isEmpty else {
      throw TTSError.invalidRequest("Voice reference contains no complete audio frame")
    }
    if let cacheURL {
      try FileManager.default.createDirectory(
        at: cacheURL.deletingLastPathComponent(), withIntermediateDirectories: true)
      try JSONEncoder().encode(
        Cache(
          schemaVersion: 1, audioFingerprint: fingerprint,
          codecRevision: metadata.source_revision, audioSeconds: reader.duration, codes: codes)
      ).write(to: cacheURL, options: .atomic)
    }
    return try MOSSVoiceConditioning(
      voice: voice, audioCodes: codes, codecRevision: metadata.source_revision,
      audioSeconds: reader.duration)
  }
}

final class MOSSReferenceNetwork {
  struct Metadata: Decodable {
    let schema_version: Int
    let model_family, precision, source_revision: String
    let sample_rate, downsample_rate, context_seconds: Int
    let weight_files: [String]
    let channels: Int?
    let encoder: [StageSpecification]
  }
  struct StageSpecification: Decodable {
    let module_type: String
    let patch_size, d_model, num_heads, num_layers: Int?
    let context_duration: Double?
  }
  private struct Layer {
    let norm1, bias1, norm2, bias2, qkv, out, up, down, scale1, scale2: MLXArray
    var keys, values: MLXArray?
  }
  private struct Stage {
    let channels, heads, window, patch: Int
    let input, output: MLXArray?
    var offset = 0
    var layers: [Layer]
  }
  private var stages: [Stage] = []
  private var finalPatch = 1
  private let interleavedValuesPerFrame: Int
  init(directory: URL) throws {
    let metadata = try JSONDecoder().decode(
      Metadata.self, from: Data(contentsOf: directory.appending(path: "metadata.json")))
    let mono =
      metadata.schema_version == 1 && metadata.sample_rate == 24000
      && metadata.downsample_rate == 1920
    let stereo =
      metadata.schema_version == 2 && metadata.sample_rate == 48000
      && metadata.downsample_rate == 3840 && metadata.channels == 2
    let nano =
      metadata.schema_version == 3 && metadata.sample_rate == 48000
      && metadata.downsample_rate == 3840 && metadata.channels == 2
    guard mono || stereo || nano, metadata.model_family == "moss_voice_encoder",
      metadata.precision == "float32",
      metadata.context_seconds == 10,
      metadata.source_revision.count == 40, metadata.source_revision.allSatisfy(\.isHexDigit),
      metadata.weight_files.allSatisfy({
        !$0.contains("/") && !$0.contains("..") && $0.hasSuffix(".safetensors")
      })
    else {
      throw MOSSError.invalidBundle("unsupported voice encoder metadata")
    }
    interleavedValuesPerFrame = metadata.downsample_rate * (metadata.channels ?? 1)
    var weights: [String: MLXArray] = [:]
    for name in metadata.weight_files {
      let values = try loadArrays(url: directory.appending(path: name))
      eval(Array(values.values))
      for (key, value) in values { weights[key] = value }
    }
    func take(_ name: String) throws -> MLXArray {
      guard let value = weights.removeValue(forKey: name), value.dtype == .float32 else {
        throw MOSSError.invalidBundle("missing FP32 encoder tensor \(name)")
      }
      return value
    }
    var rate = Double(metadata.sample_rate * (metadata.channels ?? 1))
    var patch = 1
    for (index, spec) in metadata.encoder.enumerated() {
      if spec.module_type == "PatchedPretransform" {
        guard let size = spec.patch_size, size > 0 else {
          throw MOSSError.invalidBundle("Invalid encoder patch")
        }
        patch = size
        rate /= Double(size)
        continue
      }
      guard spec.module_type == "Transformer", let channels = spec.d_model,
        let count = spec.num_layers,
        let heads = spec.num_heads, channels == heads * 64,
        nano
          ? channels == 256 && [2, 4].contains(count)
          : [768, 1280].contains(channels) && [12, 32].contains(count)
      else {
        throw MOSSError.invalidBundle("Invalid encoder stage")
      }
      let seconds = spec.context_duration ?? Double(metadata.context_seconds)
      guard seconds > 0 else { throw MOSSError.invalidBundle("Invalid encoder context") }
      let window = Int((rate * seconds).rounded())
      let prefix = "encoder.\(index)."
      let input = weights.removeValue(forKey: prefix + "input_proj.weight")
      let output = weights.removeValue(forKey: prefix + "output_proj.weight")
      var layers: [Layer] = []
      for number in 0..<count {
        let p = prefix + "transformer.layers.\(number)."
        layers.append(
          try Layer(
            norm1: take(p + "norm1.weight"), bias1: take(p + "norm1.bias"),
            norm2: take(p + "norm2.weight"), bias2: take(p + "norm2.bias"),
            qkv: take(p + "self_attn.in_projs.0.weight"),
            out: take(p + "self_attn.out_projs.0.weight"),
            up: take(p + "linear1.weight"), down: take(p + "linear2.weight"),
            scale1: take(p + "layer_scale_1.scale"), scale2: take(p + "layer_scale_2.scale")))
      }
      stages.append(
        Stage(
          channels: channels, heads: channels / 64, window: window, patch: patch,
          input: input, output: output, layers: layers))
      patch = 1
    }
    finalPatch = patch
    guard !nano || finalPatch == 4 && stages.count == 4 else {
      throw MOSSError.invalidBundle("Invalid Nano encoder patches")
    }
  }
  func encode(_ audio: [Float]) -> MLXArray {
    let frames = (audio.count + interleavedValuesPerFrame - 1) / interleavedValuesPerFrame
    let padded =
      audio + Array(repeating: Float(0), count: frames * interleavedValuesPerFrame - audio.count)
    var x = MLXArray(padded, [padded.count, 1])
    for index in stages.indices {
      var stage = stages[index]
      let channels = x.dim(1)
      let count = x.dim(0) / stage.patch
      x = x.reshaped(count, stage.patch, channels).transposed(0, 2, 1).reshaped(
        count, channels * stage.patch)
      if let input = stage.input { x = matmul(x, input.T) }
      let past = stage.layers[0].keys?.dim(2) ?? 0
      let qpos = MLXArray(stage.offset..<stage.offset + count).reshaped(1, 1, count, 1)
      let kpos = MLXArray((stage.offset - past)..<(stage.offset + count)).reshaped(
        1, 1, 1, past + count)
      let mask = (kpos .<= qpos) .&& ((qpos - kpos) .< stage.window)
      for layerIndex in stage.layers.indices {
        var layer = stage.layers[layerIndex]
        let projected = matmul(
          layerNorm(x, weight: layer.norm1, bias: layer.bias1, eps: 1e-5), layer.qkv.T)
        let c = stage.channels
        let h = stage.heads
        var q = projected[0..., 0..<c].reshaped(1, count, h, 64).transposed(0, 2, 1, 3)
        var k = projected[0..., c..<2 * c].reshaped(1, count, h, 64).transposed(0, 2, 1, 3)
        let v = projected[0..., 2 * c..<3 * c].reshaped(1, count, h, 64).transposed(0, 2, 1, 3)
        q = MLXFast.RoPE(
          q, dimensions: 64, traditional: true, base: 10000, scale: 1, offset: stage.offset)
        k = MLXFast.RoPE(
          k, dimensions: 64, traditional: true, base: 10000, scale: 1, offset: stage.offset)
        let keys = layer.keys.map { concatenated([$0, k], axis: 2) } ?? k
        let values = layer.values.map { concatenated([$0, v], axis: 2) } ?? v
        let attention = MLXFast.scaledDotProductAttention(
          queries: q, keys: keys, values: values, scale: 0.125, mask: mask
        )
        .transposed(0, 2, 1, 3).reshaped(count, c)
        x = x + matmul(attention, layer.out.T) * layer.scale1
        let hidden = matmul(
          layerNorm(x, weight: layer.norm2, bias: layer.bias2, eps: 1e-5), layer.up.T)
        x = x + matmul(gelu(hidden), layer.down.T) * layer.scale2
        let first = max(0, keys.dim(2) - stage.window)
        layer.keys = keys[0..., 0..., first..., 0...]
        layer.values = values[0..., 0..., first..., 0...]
        eval(x, layer.keys!, layer.values!)
        stage.layers[layerIndex] = layer
      }
      if let output = stage.output { x = matmul(x, output.T) }
      eval(x)
      stage.offset += count
      stages[index] = stage
    }
    if finalPatch > 1 {
      x = x.reshaped(x.dim(0) / finalPatch, finalPatch, x.dim(1)).transposed(0, 2, 1).reshaped(
        x.dim(0) / finalPatch, x.dim(1) * finalPatch)
    }
    return x
  }
}
