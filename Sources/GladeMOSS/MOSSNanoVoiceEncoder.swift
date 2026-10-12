@preconcurrency import AVFoundation
import Foundation
import Glade
import MLX

/// Original FP32 Nano codec encoding. The upstream Nano reference pipeline
/// resamples and duplicates mono into stereo without changing loudness.
public actor MOSSNanoVoiceEncoder {
  private struct Encoded: Codable {
    let schemaVersion: Int
    let audioFingerprint, codecRevision: String
    let audioSeconds: Double
    let codes: [Int32]
  }
  private let encoderDirectory, codecDirectory: URL
  public init(encoderDirectory: URL, codecDirectory: URL) {
    self.encoderDirectory = encoderDirectory
    self.codecDirectory = codecDirectory
  }
  public func encode(_ voice: TTSVoiceReference, cacheDirectory: URL? = nil) throws -> [Int32] {
    try Task.checkCancellation()
    let metadata = try JSONDecoder().decode(
      MOSSReferenceNetwork.Metadata.self,
      from: Data(contentsOf: encoderDirectory.appending(path: "metadata.json")))
    let codec =
      try JSONSerialization.jsonObject(
        with: Data(contentsOf: codecDirectory.appending(path: "metadata.json"))) as? [String: Any]
    guard metadata.schema_version == 3, metadata.sample_rate == 48000, metadata.channels == 2,
      codec?["schema_version"] as? Int == 3,
      codec?["revision"] as? String == metadata.source_revision
    else {
      throw MOSSError.invalidBundle("Reference encoder does not match the Nano codec")
    }
    let fingerprint = try voice.audioFingerprint()
    let cache = cacheDirectory?.appending(
      path: "moss-nano-\(metadata.source_revision)-\(fingerprint).json")
    if let cache, FileManager.default.fileExists(atPath: cache.path) {
      let stored = try JSONDecoder().decode(Encoded.self, from: Data(contentsOf: cache))
      guard stored.schemaVersion == 3, stored.codecRevision == metadata.source_revision,
        stored.audioFingerprint == fingerprint, !stored.codes.isEmpty,
        stored.codes.count.isMultiple(of: 16), stored.codes.count <= 16 * 250,
        stored.audioSeconds.isFinite, (0.08...20).contains(stored.audioSeconds),
        stored.codes.allSatisfy({ (0..<1024).contains($0) })
      else { throw MOSSError.invalidBundle("Invalid cached Nano reference") }
      try Task.checkCancellation()
      return stored.codes
    }
    let reader = try MOSSLocalReferenceReader(voice.audioURL)
    let quantizer = try MOSSReferenceQuantizer(codecDirectory: codecDirectory, codebooks: 16)
    var network: MOSSReferenceNetwork? = try MOSSReferenceNetwork(directory: encoderDirectory)
    defer {
      network = nil
      Memory.clearCache()
    }
    var pending: [Float] = []
    var codes: [Int32] = []
    var count = 0
    func encode(_ values: [Float]) throws {
      let frames = values.count / 7680
      let latent = network!.encode(values).transposed(1, 0).asArray(Float.self)
      guard latent.count == 768 * frames else {
        throw MOSSError.invalidBundle("Invalid Nano encoder output")
      }
      codes += try quantizer.encode(latent: latent, frames: frames)
    }
    while let pcm = try reader.read() {
      try Task.checkCancellation()
      count += pcm.count
      guard count <= 20 * 96000, pcm.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Use a finite Nano voice reference no longer than 20 seconds")
      }
      pending += pcm
      while pending.count >= 7680 * 16 {
        try encode(Array(pending.prefix(7680 * 16)))
        pending.removeFirst(7680 * 16)
      }
    }
    guard count >= 7680 else {
      throw TTSError.invalidRequest("Nano voice reference must contain at least 80 ms of audio")
    }
    if !pending.isEmpty {
      pending += Array(repeating: 0, count: (pending.count + 7679) / 7680 * 7680 - pending.count)
      try encode(pending)
    }
    try Task.checkCancellation()
    if let cache {
      try FileManager.default.createDirectory(
        at: cache.deletingLastPathComponent(), withIntermediateDirectories: true)
      try JSONEncoder().encode(
        Encoded(
          schemaVersion: 3, audioFingerprint: fingerprint, codecRevision: metadata.source_revision,
          audioSeconds: Double(count) / 96000, codes: codes)
      ).write(to: cache, options: .atomic)
    }
    return codes
  }
  package func check(_ waveform: [Float], expected: [Float], codes: [Int32]) throws -> [String:
    Double]
  {
    let network = try MOSSReferenceNetwork(directory: encoderDirectory)
    var actual: [Float] = []
    for start in stride(from: 0, to: waveform.count, by: 7680 * 16) {
      try Task.checkCancellation()
      actual += network.encode(Array(waveform[start..<min(waveform.count, start + 7680 * 16)]))
        .asArray(Float.self)
    }
    // Each chunk is time-major; the native fixture is channels × time.
    let frames = actual.count / 768
    let channelMajor = (0..<768).flatMap { c in (0..<frames).map { actual[$0 * 768 + c] } }
    guard channelMajor.count == expected.count else {
      throw TTSError.invalidRequest("Nano encoder fixture shape differs")
    }
    let numerator = zip(channelMajor, expected).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }
    let denominator = expected.reduce(0.0) { $0 + Double($1) * Double($1) }
    let quantizer = try MOSSReferenceQuantizer(codecDirectory: codecDirectory, codebooks: 16)
    let encoded = try quantizer.encode(latent: channelMajor, frames: frames)
    guard encoded.count == codes.count else {
      throw TTSError.invalidRequest("Nano reference code shape differs")
    }
    return [
      "relative_rms": sqrt(numerator / max(denominator, 1e-30)),
      "matching_codes_fraction": Double(zip(encoded, codes).filter { $0 == $1 }.count)
        / Double(codes.count),
    ]
  }
}
