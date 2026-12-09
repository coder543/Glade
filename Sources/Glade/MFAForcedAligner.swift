import Foundation
import OSLog
import STTMFA

/// Original MFA GMM/HMM weights and pronunciation dictionary. No neural
/// conversion, quantization, Python runtime or on-device specialization.
public struct MFAForcedAlignerBundle: Sendable {
  public static let repository = "MontrealCorpusTools/english_us_arpa"
  public static let requiredFiles = [
    "acoustic/final.alimdl", "acoustic/tree", "acoustic/lda.mat",
    "acoustic/meta.json", "acoustic/phones.txt", "dictionary/english_us_arpa.dict", "README.md",
  ]
  public let directory: URL
  public let maximumAudioSeconds: Double
  public let version: String
  fileprivate let metadata: Metadata

  fileprivate struct Metadata: Decodable, Sendable {
    struct Features: Decodable, Sendable {
      let sample_frequency, frame_shift, frame_length, low_frequency, high_frequency: Double
      let dither, energy_floor, cepstral_lifter, preemphasis_coefficient: Double
      let num_coefficients, num_mel_bins, splice_left_context, splice_right_context: Int
      let snip_edges, use_energy, use_pitch: Bool
    }
    struct Dictionary: Decodable, Sendable { let position_dependent_phones: Bool }
    let version, architecture, oov_phone, optional_silence_phone: String
    let features: Features
    let dictionaries: Dictionary
    let silence_probability, initial_silence_probability, final_silence_correction,
      final_non_silence_correction: Double
  }

  public init(directory: URL, maximumAudioSeconds: Double = 60) throws {
    let metadata = try BundleJSON.decode(Metadata.self, directory: directory, file: "acoustic/meta.json")
    let f = metadata.features
    guard metadata.architecture == "gmm-hmm", metadata.oov_phone == "spn",
      metadata.optional_silence_phone == "sil",
      !metadata.dictionaries.position_dependent_phones, !f.use_energy, !f.use_pitch,
      f.sample_frequency == 16000, f.frame_shift == 10, f.frame_length == 25,
      f.num_coefficients == 13, f.num_mel_bins == 23, f.splice_left_context == 3,
      f.splice_right_context == 3,
      [
        f.low_frequency, f.high_frequency, f.dither, f.energy_floor, f.cepstral_lifter,
        f.preemphasis_coefficient,
      ].allSatisfy(\.isFinite),
      f.low_frequency >= 0, f.high_frequency > f.low_frequency, f.high_frequency <= 8000,
      f.dither >= 0, f.energy_floor >= 0, (0...1).contains(f.preemphasis_coefficient),
      [metadata.silence_probability, metadata.initial_silence_probability].allSatisfy({
        $0 > 0 && $0 < 1
      }),
      [metadata.final_silence_correction, metadata.final_non_silence_correction].allSatisfy({
        $0.isFinite && $0 > 0
      }),
      maximumAudioSeconds.isFinite, (1...120).contains(maximumAudioSeconds),
      Self.requiredFiles.allSatisfy({
        FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
      })
    else {
      throw STTError.unsupportedConfiguration("unsupported or incomplete English MFA acoustic model")
    }
    self.directory = directory
    self.maximumAudioSeconds = maximumAudioSeconds
    self.metadata = metadata
    version = metadata.version
  }

  public func alignment() -> STTForcedAlignment {
    STTForcedAlignment(language: .english) {
      STTFallbackWordAligner(
        primary: MFAForcedAligner(bundle: self), overlapsRecordingFallback: true)
    }
  }
}

private final class MFANativeEngine: @unchecked Sendable {
  // Inference is serialized by the aligner actor. Only its atomic cancellation
  // flag is touched by the cancellation handler on another thread.
  let handle: OpaquePointer
  init(bundle: MFAForcedAlignerBundle) throws {
    let m = bundle.metadata
    let f = m.features
    let options = STTMFAOptions(
      dither: f.dither, frame_shift: f.frame_shift, frame_length: f.frame_length,
      low_frequency: f.low_frequency, high_frequency: f.high_frequency,
      preemphasis: f.preemphasis_coefficient, cepstral_lifter: f.cepstral_lifter,
      energy_floor: f.energy_floor,
      silence_probability: m.silence_probability,
      initial_silence_probability: m.initial_silence_probability,
      final_silence_correction: m.final_silence_correction,
      final_non_silence_correction: m.final_non_silence_correction,
      snip_edges: f.snip_edges ? 1 : 0, num_coefficients: Int32(f.num_coefficients),
      num_mel_bins: Int32(f.num_mel_bins), splice_context: Int32(f.splice_left_context))
    var error = [CChar](repeating: 0, count: 2048)
    guard
      let handle = stt_mfa_create(
        bundle.directory.appendingPathComponent("acoustic").path,
        bundle.directory.appendingPathComponent("dictionary/english_us_arpa.dict").path,
        options, &error, error.count)
    else {
      throw STTError.invalidBundle(
        String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))
    }
    self.handle = handle
  }
  deinit { stt_mfa_destroy(handle) }
  func cancel() { stt_mfa_cancel(handle) }
}

public struct MFAAlignedPrefix: Sendable {
  public let words: [STTWordTiming]
  /// End of the final completely aligned source word, including punctuation.
  public let sourceEndUTF16: Int
}

public actor MFAForcedAligner: STTForcedAligning {
  public nonisolated var maximumAudioSeconds: Double { bundle.maximumAudioSeconds }
  public nonisolated let bundle: MFAForcedAlignerBundle
  private var engine: MFANativeEngine?
  private let logger = Logger(subsystem: "Glade", category: "MFAAlignment")
  public init(bundle: MFAForcedAlignerBundle) { self.bundle = bundle }
  public nonisolated func isLanguageQualified(_ language: GladeLanguage) -> Bool {
    language.code == "en"
  }
  public func prepare() async throws {
    try Task.checkCancellation()
    if engine == nil { engine = try MFANativeEngine(bundle: bundle) }
    try Task.checkCancellation()
  }
  public func unload() async { engine = nil }
  public func wordTimings(pcm pcm16k: STTMono16kPCM, transcript: String, language: GladeLanguage = .english) async throws
    -> [STTWordTiming]
  {
    let pcm = pcm16k.samples
    let (text, ranges, code, duration) = try await align(
      pcm: pcm, transcript: transcript, language: language, prefix: false)
    if text.words.isEmpty { return [] }
    let words = try text.wordTimings(spans: ranges, duration: duration, allowsPartial: code == 3)
    if code == 3 {
      let estimated = text.words.filter { word in word.units.contains { ranges[$0] == nil } }.count
      logger.notice(
        "Recovered incomplete MFA path: estimated \(estimated) of \(words.count) words in a \(duration) second window"
      )
    }
    let (_, wideRanges, wideCode, _) = try await align(
      pcm: pcm, transcript: transcript, language: language, prefix: false, wide: true)
    let wideWords = try text.wordTimings(
      spans: wideRanges, duration: duration, allowsPartial: wideCode == 3)
    if let uncertain = try STTUncertainWordAlignment(narrow: words, wide: wideWords) {
      throw uncertain
    }
    return wideWords
  }
  /// The supplied transcript may continue beyond the end of this audio.
  /// Returns only complete words on the best acoustic path; no tail interpolation.
  public func alignedPrefix(pcm pcm16k: STTMono16kPCM, transcript: String, language: GladeLanguage = .english) async throws
    -> MFAAlignedPrefix
  {
    let pcm = pcm16k.samples
    let (text, ranges, _, duration) = try await align(
      pcm: pcm, transcript: transcript, language: language, prefix: true)
    if text.words.isEmpty { return MFAAlignedPrefix(words: [], sourceEndUTF16: 0) }
    let words = try text.verifiedPrefix(spans: ranges, duration: duration)
    return MFAAlignedPrefix(
      words: words, sourceEndUTF16: words.isEmpty ? 0 : text.words[words.count - 1].sourceEndUTF16)
  }
  private func align(
    pcm: [Float], transcript: String, language: GladeLanguage, prefix: Bool, wide: Bool = false
  ) async throws
    -> (MFAAlignmentText, [Range<Int>?], Int32, Double)
  {
    guard isLanguageQualified(language) else {
      throw STTError.unsupportedLanguage("MFA English alignment requires English text")
    }
    let text = MFAAlignmentText(transcript: transcript)
    if text.words.isEmpty { return (text, [], 0, Double(pcm.count) / 16000) }
    guard text.units.count <= 4096 else {
      throw STTError.invalidInput("MFA transcript exceeds its bounded word count")
    }
    guard !pcm.isEmpty, pcm.count <= Int(bundle.maximumAudioSeconds * 16000),
      pcm.allSatisfy(\.isFinite)
    else {
      throw STTError.invalidInput(
        "MFA audio must be finite 16 kHz PCM within its bounded alignment window")
    }
    try await prepare()
    let engine = engine!
    stt_mfa_reset_cancellation(engine.handle)
    var spans = [STTMFAWordSpan](
      repeating: .init(start_frame: 0, end_frame: 0), count: text.units.count)
    var error = [CChar](repeating: 0, count: 2048)
    let code = try await withTaskCancellationHandler {
      try Task.checkCancellation()
      return pcm.withUnsafeBufferPointer { samples in
        let align = prefix ? stt_mfa_align_prefix : (wide ? stt_mfa_align_wide : stt_mfa_align)
        return align(
          engine.handle, samples.baseAddress, Int32(samples.count),
          text.units.joined(separator: " "),
          &spans, Int32(spans.count), &error, error.count)
      }
    } onCancel: {
      engine.cancel()
    }
    if code == 2 { throw CancellationError() }
    guard code == 0 || code == 3 else {
      throw STTError.stageFailed("MFA alignment",
        String(decoding: error.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self))
    }
    try Task.checkCancellation()
    let duration = Double(pcm.count) / 16000
    let ranges: [Range<Int>?] = spans.map { span in
      span.start_frame >= 0 && span.end_frame > span.start_frame
        ? Int(span.start_frame)..<Int(span.end_frame) : nil
    }
    return (text, ranges, code, duration)
  }

}

struct MFAAlignmentText {
  struct Word {
    let text: String
    let units: Range<Int>
    let sourceEndUTF16: Int
  }
  var words: [Word] = []
  var units: [String] = []

  /// Partial paths identify a completed prefix, not arbitrary failed words.
  /// Accept small tail gaps only, keeping every verified boundary untouched.
  func wordTimings(spans: [Range<Int>?], duration: Double, allowsPartial: Bool) throws
    -> [STTWordTiming]
  {
    guard spans.count == units.count, duration.isFinite, duration > 0 else {
      throw STTError.stageFailed("MFA alignment", "invalid word spans")
    }
    var result = try verifiedPrefix(spans: spans, duration: duration)
    let missing = words.count - result.count
    guard missing > 0 else { return result }
    let start = result.last?.endSeconds ?? 0
    // Both limits apply to this bounded window, never a whole recording.
    // A long unanchored silence is not a plausible word-sized gap.
    guard allowsPartial, !result.isEmpty, missing * 10 <= words.count,
      duration > start, duration - start <= duration * 0.1,
      words.dropFirst(result.count).allSatisfy({ word in
        word.units.contains { spans[$0] == nil }
      })
    else {
      throw STTError.stageFailed("MFA alignment",
        "MFA could align only \(result.count) of \(words.count) words in a \(duration) second window"
      )
    }
    let step = (duration - start) / Double(missing)
    for index in 0..<missing {
      result.append(
        .init(
          text: words[result.count].text, startSeconds: start + Double(index) * step,
          endSeconds: index == missing - 1 ? duration : start + Double(index + 1) * step,
          isEstimated: true))
    }
    return result
  }
  func verifiedPrefix(spans: [Range<Int>?], duration: Double) throws -> [STTWordTiming] {
    guard spans.count == units.count, duration.isFinite, duration > 0 else {
      throw STTError.stageFailed("MFA alignment", "invalid word spans")
    }
    var result: [STTWordTiming] = []
    for word in words {
      guard word.units.allSatisfy({ spans[$0] != nil }) else { break }
      let first = spans[word.units.lowerBound]!
      let last = spans[word.units.upperBound - 1]!
      let start = Double(first.lowerBound) * 0.01
      let end = min(duration, Double(last.upperBound) * 0.01)
      guard end > start, start >= (result.last?.endSeconds ?? 0), start < duration else {
        throw STTError.stageFailed("MFA alignment", "invalid word boundary")
      }
      result.append(.init(text: word.text, startSeconds: start, endSeconds: end))
    }
    return result
  }
  init(transcript: String) {
    let expression = try! NSRegularExpression(pattern: "[a-z0-9]+(?:'[a-z]+)*")
    let number = NumberFormatter()
    number.locale = Locale(identifier: "en_US")
    number.numberStyle = .spellOut
    let sourceText = transcript as NSString
    let tokens = try! NSRegularExpression(pattern: #"\S+"#)
    for match in tokens.matches(
      in: transcript, range: NSRange(location: 0, length: sourceText.length))
    {
      let token = sourceText.substring(with: match.range)
      let folded = token.folding(
        options: [.diacriticInsensitive, .caseInsensitive], locale: Locale(identifier: "en_US")
      )
      .replacingOccurrences(of: "’", with: "'").lowercased()
      let numeric = folded.trimmingCharacters(in: CharacterSet(charactersIn: ".,!?:;"))
      let value = numeric.range(of: "^[+-]?[0-9]+(?:\\.[0-9]+)?$", options: .regularExpression)
        .flatMap { _ in Double(numeric) }
      let normalized =
        value.flatMap { $0.isFinite ? number.string(from: NSNumber(value: $0)) : nil } ?? folded
      let source = normalized as NSString
      let normalizedWords = expression.matches(
        in: normalized, range: NSRange(location: 0, length: source.length)
      )
      .map { source.substring(with: $0.range) }
      guard !normalizedWords.isEmpty else { continue }
      let first = units.count
      units += normalizedWords
      words.append(
        .init(text: token, units: first..<units.count, sourceEndUTF16: NSMaxRange(match.range)))
    }
  }
}
