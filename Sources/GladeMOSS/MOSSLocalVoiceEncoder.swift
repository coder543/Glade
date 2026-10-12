@preconcurrency import AVFoundation
import Foundation
import Glade
import MLX

/// Encode a reference with the v2 codec before loading the language transformer.
/// Mono references duplicate into stereo, following the upstream processor.
public actor MOSSLocalVoiceEncoder {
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
    guard metadata.schema_version == 2, metadata.sample_rate == 48000, metadata.channels == 2,
      codec?["revision"] as? String == metadata.source_revision
    else { throw MOSSError.invalidBundle("Reference encoder does not match the v2 codec") }
    let fingerprint = try voice.audioFingerprint()
    let cache = cacheDirectory?.appending(
      path: "moss-v2-\(metadata.source_revision)-\(fingerprint).json")
    if let cache, FileManager.default.fileExists(atPath: cache.path) {
      let stored = try JSONDecoder().decode(Encoded.self, from: Data(contentsOf: cache))
      guard stored.schemaVersion == 2, stored.codecRevision == metadata.source_revision,
        stored.audioFingerprint == fingerprint, !stored.codes.isEmpty,
        stored.codes.count.isMultiple(of: 12), stored.codes.count <= 12 * 7500,
        stored.audioSeconds.isFinite, (0.08...600).contains(stored.audioSeconds),
        stored.codes.allSatisfy({ (0..<1024).contains($0) })
      else {
        throw MOSSError.invalidBundle("Invalid cached v2 reference")
      }
      try Task.checkCancellation()
      return stored.codes
    }
    let meter = try MOSSLocalReferenceReader(voice.audioURL)
    var energy = 0.0
    var count = 0
    while let pcm = try meter.read() {
      try Task.checkCancellation()
      guard pcm.allSatisfy(\.isFinite) else {
        throw TTSError.invalidRequest("Nonfinite reference audio")
      }
      energy += pcm.reduce(0.0) { $0 + Double($1) * Double($1) }
      count += pcm.count
    }
    guard count >= 7680, count <= 600 * 48000 * 2 else {
      throw TTSError.invalidRequest("Use a voice reference between 80 ms and ten minutes")
    }
    let gain = Float(pow(10, min(3, max(-3, -20 - 10 * log10(energy / Double(count) + 1e-9))) / 20))
    let reader = try MOSSLocalReferenceReader(voice.audioURL)
    let quantizer = try MOSSReferenceQuantizer(codecDirectory: codecDirectory, codebooks: 12)
    var network: MOSSReferenceNetwork? = try MOSSReferenceNetwork(directory: encoderDirectory)
    defer {
      network = nil
      Memory.clearCache()
    }
    var pending: [Float] = []
    var codes: [Int32] = []
    func encode(_ values: [Float]) throws {
      let frames = values.count / 7680
      guard frames > 0 else { return }
      let latents = network!.encode(values).transposed(1, 0).asArray(Float.self)
      let actual = latents.count / 768
      let valid = (0..<768).flatMap { Array(latents[$0 * actual..<$0 * actual + frames]) }
      codes += try quantizer.encode(latent: valid, frames: frames)
    }
    while let pcm = try reader.read() {
      try Task.checkCancellation()
      pending += pcm.map { $0 * gain }
      while pending.count >= 7680 * 16 {
        try encode(Array(pending.prefix(7680 * 16)))
        pending.removeFirst(7680 * 16)
      }
    }
    if !pending.isEmpty {
      // The native codec pads the final waveform to a full 80 ms frame.
      let size = (pending.count + 7679) / 7680 * 7680
      pending += Array(repeating: 0, count: size - pending.count)
      try encode(pending)
    }
    if let cache {
      try Task.checkCancellation()
      try FileManager.default.createDirectory(
        at: cache.deletingLastPathComponent(), withIntermediateDirectories: true)
      let data = Encoded(
        schemaVersion: 2, audioFingerprint: fingerprint, codecRevision: metadata.source_revision,
        audioSeconds: Double(count) / (48000 * 2), codes: codes)
      try JSONEncoder().encode(data).write(to: cache, options: .atomic)
    }
    return codes
  }
}

final class MOSSLocalReferenceReader {
  private let file: AVAudioFile
  private let converter: AVAudioConverter
  private let output: AVAudioFormat
  private var ended = false
  init(_ url: URL) throws {
    file = try AVAudioFile(forReading: url)
    guard (1...2).contains(file.processingFormat.channelCount) else {
      throw TTSError.invalidRequest("Use a mono or stereo voice reference")
    }
    output = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 2)!
    guard let value = AVAudioConverter(from: file.processingFormat, to: output) else {
      throw TTSError.invalidRequest("Unsupported reference audio")
    }
    converter = value
    converter.channelMap = file.processingFormat.channelCount == 1 ? [0, 0] : [0, 1]
  }
  func read() throws -> [Float]? {
    if ended { return nil }
    let input = AVAudioPCMBuffer(
      pcmFormat: file.processingFormat,
      frameCapacity: AVAudioFrameCount(file.processingFormat.sampleRate * 1.28))!
    let remaining = file.length - file.framePosition
    if remaining > 0 {
      try file.read(
        into: input, frameCount: AVAudioFrameCount(min(remaining, Int64(input.frameCapacity))))
    }
    let buffer = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: 61440 + 512)!
    var supplied = false
    var failure: NSError?
    let status = converter.convert(to: buffer, error: &failure) { _, state in
      if input.frameLength == 0 {
        state.pointee = .endOfStream
        return nil
      }
      if supplied {
        state.pointee = .noDataNow
        return nil
      }
      supplied = true
      state.pointee = .haveData
      return input
    }
    if let failure { throw failure }
    guard status != .error else {
      throw TTSError.invalidRequest("Reference audio conversion failed")
    }
    ended = status == .endOfStream
    if buffer.frameLength == 0 { return ended ? nil : try read() }
    return (0..<Int(buffer.frameLength)).flatMap {
      [buffer.floatChannelData![0][$0], buffer.floatChannelData![1][$0]]
    }
  }
}
