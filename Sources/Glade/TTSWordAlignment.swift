@preconcurrency import AVFoundation
import Foundation

public struct TTSAlignedWord: Sendable, Equatable, Codable {
  public let text: String
  /// UTF-16 range in the update's sourceText, including attached punctuation.
  public let sourceRangeUTF16: Range<Int>
  /// Seconds relative to this update's source scope, not to a PCM callback.
  public let startSeconds, endSeconds: Double
}

public struct TTSWordTimingUpdate: Sendable, Codable {
  /// Original request index for ordered synthesis; chunk path for explicitly
  /// completion-ordered offline synthesis.
  public let order: [Int]
  public let sourceText: String
  /// Add to word times for playback/seeking on the ordered audio timeline.
  /// Nil for completion-order output, whose preceding durations are unknown.
  public let audioOffsetSeconds: Double?
  /// Append-only word boundaries. Previously reported words never move.
  public let words: [TTSAlignedWord]
  public let isFinal: Bool
  public let complete: Bool
  /// Alignment failure does not discard otherwise valid synthesized audio.
  public let unavailableReason: String?
}

public struct TTSWordAlignment: Sendable {
  let engine: any TTSPrefixAligning
  let interval: Double
  let receive: @Sendable (TTSWordTimingUpdate) async throws -> Void

  /// Optional English alignment. No download, specialization, or alignment is
  /// triggered unless the client supplies this configuration to a TTS run.
  public init(
    mfa bundle: MFAForcedAlignerBundle, updateIntervalSeconds: Double = 5,
    receive: @escaping @Sendable (TTSWordTimingUpdate) async throws -> Void
  ) throws {
    try self.init(
      engine: MFAForcedAligner(bundle: bundle), interval: updateIntervalSeconds, receive: receive)
  }
  init(
    engine: any TTSPrefixAligning, interval: Double,
    receive: @escaping @Sendable (TTSWordTimingUpdate) async throws -> Void
  ) throws {
    guard interval.isFinite, (1...30).contains(interval) else {
      throw TTSError.invalidRequest("Invalid TTS word alignment update interval")
    }
    self.engine = engine
    self.interval = interval
    self.receive = receive
  }

  static func sourceMappingUnavailableReason(
    sourceText: String?, spokenFragments: [String]
  ) -> String? {
    guard let sourceText else { return nil }
    let source = MFAAlignmentText(transcript: sourceText).units
    let spoken = spokenFragments.flatMap { MFAAlignmentText(transcript: $0).units }
    guard source == spoken else {
      return
        "Word timings cannot be mapped to the supplied text after the model's text normalization."
    }
    return nil
  }

  static func sourceMappingUnavailableReason(
    for request: TTSRequest, using resolver: (any TTSSourceAlignmentResolving)?
  ) async throws -> String? {
    guard let resolver else { return nil }
    do {
      return try await resolver.sourceAlignmentUnavailableReason(for: request)
    } catch is CancellationError {
      throw CancellationError()
    } catch {
      return "Word timings are unavailable: \(error.localizedDescription)"
    }
  }
}

protocol TTSPrefixAligning: Actor {
  nonisolated var maximumAudioSeconds: Double { get }
  func alignedPrefix(pcm: STTMono16kPCM, transcript: String, language: String) async throws
    -> MFAAlignedPrefix
  func unload() async
}
extension MFAForcedAligner: TTSPrefixAligning {}

/// One bounded acoustic window, one source cursor, no ASR pass. This actor is
/// created per run so cancellation or a failed alignment cannot leak cursors
/// into a later request. The client owns the delivered audio and word index.
actor TTSWordTimingCollector {
  let configuration: TTSWordAlignment
  private(set) var inferenceSeconds = 0.0
  private var order: [Int]?, text = "", offset: Double?
  private var pcm: [Float] = [], frame = 0, cursor = 0, attempted = 0
  private var converter = STTAudioBufferConverter()
  private var reason: String?
  private var speechEnded = false

  init(_ configuration: TTSWordAlignment) { self.configuration = configuration }

  func append(
    _ audio: TTSAudio, order: [Int], text: String?, language: String,
    offset: Double?, unavailableReason: String? = nil
  ) async throws {
    if self.order != order {
      try await endScope()
      self.order = order
      self.text = text ?? ""
      self.offset = offset
      cursor = 0
      frame = 0
      attempted = 0
      pcm.removeAll(keepingCapacity: true)
      converter.reset()
      reason = unavailableReason
      speechEnded = false
      if text == nil || self.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
        reason = "Original text is required to align phoneme input."
      } else if !["en", "english"].contains(
        language.lowercased().split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(
          String.init) ?? "")
      {
        reason = "This MFA aligner supports English word timings."
      }
    }
    guard reason == nil, !speechEnded else { return }
    guard (8000...192000).contains(audio.sampleRate),
      let format = AVAudioFormat(
        standardFormatWithSampleRate: Double(audio.sampleRate), channels: 1)
    else {
      reason = "Unsupported sample rate for word alignment."
      return
    }
    // Conversion and inference remain bounded even for a complete five-minute
    // waveform callback. Do not make a second copy of the entire waveform.
    guard (1...2).contains(audio.channels), audio.pcm.count.isMultiple(of: audio.channels) else {
      reason = "Unsupported channel layout for word alignment."
      return
    }
    for start in stride(from: 0, to: audio.frameCount, by: 16000) {
      try Task.checkCancellation()
      let count = min(16000, audio.frameCount - start)
      let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count))!
      buffer.frameLength = buffer.frameCapacity
      let mono = audio.downmixedMono(range: start..<(start + count))
      mono.withUnsafeBufferPointer { source in
        buffer.floatChannelData![0].update(from: source.baseAddress!, count: count)
      }
      pcm.append(contentsOf: try converter.convert(buffer).samples)
      try await drain(final: false)
      if reason != nil || speechEnded {
        pcm.removeAll()
        break
      }
    }
  }

  private func drain(final: Bool) async throws {
    let capacity = Int(configuration.engine.maximumAudioSeconds * 16000)
    let interval = min(capacity, Int(configuration.interval * 16000))
    while !pcm.isEmpty, !speechEnded, reason == nil,
      final || pcm.count - attempted >= interval || pcm.count >= capacity
    {
      let source = text as NSString
      let available = source.length - cursor
      if available == 0 {
        speechEnded = true
        pcm.removeAll()
        break
      }
      let length: Int
      if available > 8192 {
        let boundary = source.rangeOfCharacter(
          from: .whitespacesAndNewlines, options: .backwards,
          range: NSRange(location: cursor, length: 8192))
        guard boundary.location != NSNotFound else {
          reason = "A source word exceeds the alignment text limit."
          break
        }
        length = NSMaxRange(boundary) - cursor
      } else {
        length = available
      }
      let remaining = source.substring(with: NSRange(location: cursor, length: length))
      let allWords = MFAAlignmentText(transcript: remaining)
      if allWords.words.isEmpty {
        cursor += length
        continue
      }
      // Limit text lookahead too: an entire ebook need not become one FST.
      let bounded = allWords.words.prefix { $0.units.upperBound <= 1024 }
      guard let last = bounded.last else {
        reason = "A source word exceeds the alignment text limit."
        break
      }
      let transcript = (remaining as NSString).substring(to: last.sourceEndUTF16)
      let count = min(capacity, pcm.count)
      let duration = Double(count) / 16000
      let result: MFAAlignedPrefix
      let started = ProcessInfo.processInfo.systemUptime
      do {
        result = try await configuration.engine.alignedPrefix(
          pcm: STTMono16kPCM(trustedSamples: Array(pcm.prefix(count))), transcript: transcript,
          language: "en")
        inferenceSeconds += ProcessInfo.processInfo.systemUptime - started
      } catch is CancellationError { throw CancellationError() } catch {
        inferenceSeconds += ProcessInfo.processInfo.systemUptime - started
        if final || pcm.count >= capacity {
          reason = error.localizedDescription
          pcm.removeAll()
        }
        attempted = pcm.count
        break
      }
      let isLastWindow = final && count == pcm.count
      let stable = result.words.prefix { $0.endSeconds <= duration - (isLastWindow ? 0 : 0.25) }
      guard !stable.isEmpty else {
        if isLastWindow || pcm.count >= capacity {
          reason = "MFA could not establish a complete word boundary."
          pcm.removeAll()
        }
        attempted = pcm.count
        break
      }
      guard stable.count <= bounded.count,
        stable.allSatisfy({
          $0.startSeconds.isFinite && $0.endSeconds.isFinite && $0.startSeconds >= 0
            && $0.endSeconds > $0.startSeconds && $0.endSeconds <= duration
        }),
        zip(stable, stable.dropFirst()).allSatisfy({ $0.endSeconds <= $1.startSeconds })
      else {
        reason = "MFA returned invalid word boundaries."
        pcm.removeAll()
        break
      }
      let words = stable.enumerated().map { index, timing in
        let source = allWords.words[index]
        return TTSAlignedWord(
          text: source.text,
          sourceRangeUTF16: cursor + source.sourceEndUTF16 - source.text.utf16.count..<cursor
            + source.sourceEndUTF16,
          startSeconds: Double(frame) / 16000 + timing.startSeconds,
          endSeconds: Double(frame) / 16000 + timing.endSeconds)
      }
      cursor += allWords.words[words.count - 1].sourceEndUTF16
      let consumed = Int((stable.last!.endSeconds * 16000).rounded())
      guard consumed > 0, consumed <= pcm.count else {
        reason = "MFA did not advance the audio cursor."
        break
      }
      frame += consumed
      pcm.removeFirst(consumed)
      attempted = 0
      speechEnded = cursor == source.length
      try await publish(words: words, final: false)
    }
  }

  private func publish(words: [TTSAlignedWord], final: Bool) async throws {
    guard let order else { return }
    try await configuration.receive(
      TTSWordTimingUpdate(
        order: order, sourceText: text, audioOffsetSeconds: offset,
        words: words, isFinal: final, complete: speechEnded && reason == nil,
        unavailableReason: reason))
  }
  func endScope() async throws {
    guard order != nil else { return }
    if reason == nil, !speechEnded {
      pcm.append(contentsOf: try converter.finish().samples)
      try await drain(final: true)
    }
    if reason == nil, !speechEnded {
      speechEnded =
        MFAAlignmentText(transcript: (text as NSString).substring(from: cursor)).words.isEmpty
    }
    if reason == nil, !speechEnded {
      reason = "Audio ended before all source words could be aligned."
    }
    try await publish(words: [], final: true)
    order = nil
    pcm.removeAll()
    converter.reset()
  }
  func close() async {
    pcm.removeAll()
    order = nil
    converter.reset()
    try? await configuration.engine.unload()
  }
}

package struct TTSStreamPacket: Sendable {
  package let requestIndex: Int
  package let audio: TTSAudio
  package init(requestIndex: Int, audio: TTSAudio) {
    self.requestIndex = requestIndex
    self.audio = audio
  }
}
