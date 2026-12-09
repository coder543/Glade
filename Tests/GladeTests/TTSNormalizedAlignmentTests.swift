import Foundation
import Testing

@testable import Glade

private final class NormalizedSessionClock: @unchecked Sendable {
  private let lock = NSLock()
  private var seconds = 0.0
  func now() -> Double { lock.withLock { seconds } }
  func advance(_ amount: Double) { lock.withLock { seconds += amount } }
}

private enum NormalizedAlignmentFixture {
  static let ordinary = "🚀 Read 42 books. Then rest."
  static let currency = "Hello there. The price is $12.50, or £20."
  static let normalizedPrice = "The price is twelve point five zero dollars , or twenty pounds ."
  static let tagged = "[Laughter] Hello there. [Breathing]"
  static let plans = [
    ordinary: ["Read forty", "two books.", "Then rest."],
    currency: ["Hello there.", normalizedPrice],
  ]

  static func fragments(_ text: String) -> [String] { plans[text] ?? [text] }
  static func spoken(_ fragment: String) -> String {
    fragment == tagged ? "Hello there." : fragment
  }
  static func audio(_ fragment: String, request: Int, part: Int) throws -> TTSAudio {
    let units = MFAAlignmentText(transcript: spoken(fragment)).units.count
    return try TTSAudio(
      pcm: Array(repeating: Float(request + 1) + Float(part) / 10, count: max(1, units) * 4000),
      sampleRate: 16000)
  }
  static func expectedPCM(_ requests: [TTSRequest]) throws -> [Float] {
    var result: [Float] = []
    for (index, request) in requests.enumerated() {
      guard case .text(let text) = request.input else { continue }
      for (part, fragment) in fragments(text).enumerated() {
        result += try audio(fragment, request: index, part: part).pcm
      }
    }
    return result
  }
}

private actor NormalizedTimingLog {
  var updates: [TTSWordTimingUpdate] = []
  var pcm: [Float] = []
  func record(_ update: TTSWordTimingUpdate) { updates.append(update) }
  func record(_ audio: TTSAudio) { pcm += audio.pcm }
}

private actor NormalizedPrefixAligner: TTSPrefixAligning {
  nonisolated var maximumAudioSeconds: Double { 4 }
  var transcripts: [String] = []
  func unload() {}
  func alignedPrefix(pcm: STTMono16kPCM, transcript: String, language: GladeLanguage) -> MFAAlignedPrefix {
    transcripts.append(transcript)
    let source = MFAAlignmentText(transcript: transcript)
    let availableUnits = pcm.count / 4000
    let complete = source.words.prefix { $0.units.upperBound <= availableUnits }
    return MFAAlignedPrefix(
      words: complete.map {
        STTWordTiming(
          text: $0.text, startSeconds: Double($0.units.lowerBound) / 4,
          endSeconds: Double($0.units.upperBound) / 4)
      },
      sourceEndUTF16: complete.last?.sourceEndUTF16 ?? 0)
  }
}

private actor NormalizingNativeTTS: TTSNativeSessionBackend, TTSSourceAlignmentResolving {
  enum MappingBehavior: Sendable { case normal, fails, cancels }
  let mappingBehavior: MappingBehavior
  let mappingClock: NormalizedSessionClock?
  var mappingChecks = 0
  init(
    _ mappingBehavior: MappingBehavior = .normal, mappingClock: NormalizedSessionClock? = nil
  ) {
    self.mappingBehavior = mappingBehavior
    self.mappingClock = mappingClock
  }
  nonisolated var synthesisCapabilities: TTSSynthesisCapabilities {
    TTSSynthesisCapabilities(incrementalAudio: true)
  }
  func prepare() {}
  func unload() {}
  func synthesize(_ request: TTSRequest) throws -> TTSAudio {
    throw TTSError.invalidRequest("The fixture uses its native session path")
  }
  func sourceAlignmentUnavailableReason(for request: TTSRequest) throws -> String? {
    mappingChecks += 1
    mappingClock?.advance(8)
    if mappingBehavior == .fails { throw TTSError.invalidRequest("Mapping fixture unavailable") }
    if mappingBehavior == .cancels { throw CancellationError() }
    guard case .text(let text) = request.input else {
      throw TTSError.invalidRequest("The fixture requires text")
    }
    return TTSWordAlignment.sourceMappingUnavailableReason(
      sourceText: request.alignmentText,
      spokenFragments: NormalizedAlignmentFixture.fragments(text).map(
        NormalizedAlignmentFixture.spoken))
  }
  func runOffline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, delivery: TTSAudioDelivery,
    receive: @escaping @Sendable (TTSOutputChunk) async throws -> Void
  ) async throws {
    for (index, request) in requests.enumerated() {
      guard case .text(let text) = request.input else { continue }
      let fragments = Array(NormalizedAlignmentFixture.fragments(text).enumerated())
      let order = delivery == .completionOrder ? Array(fragments.reversed()) : fragments
      for (part, fragment) in order {
        try await receive(
          TTSOutputChunk(
            order: [index, part], input: .text(fragment),
            audio: try NormalizedAlignmentFixture.audio(fragment, request: index, part: part)))
      }
    }
  }
  func runOnline(
    _ requests: [TTSRequest], execution: TTSExecutionPolicy, options: TTSOnlineOptions,
    buffer: TTSPlaybackBuffer, receive: @escaping @Sendable (TTSStreamPacket) async throws -> Void
  ) async throws {
    for (index, request) in requests.enumerated() {
      guard case .text(let text) = request.input else { continue }
      for (part, fragment) in NormalizedAlignmentFixture.fragments(text).enumerated() {
        let audio = try NormalizedAlignmentFixture.audio(fragment, request: index, part: part)
        let middle = audio.pcm.count / 2
        for samples in [Array(audio.pcm[..<middle]), Array(audio.pcm[middle...])] {
          try await receive(
            TTSStreamPacket(
              requestIndex: index, audio: try TTSAudio(pcm: samples, sampleRate: audio.sampleRate)))
        }
        await buffer.completedUnit()
      }
    }
  }
}

private func runNormalizedTimingFixture(
  _ requests: [TTSRequest], online: Bool, backend: NormalizingNativeTTS = .init()
) async throws -> (NormalizedTimingLog, NormalizedPrefixAligner, TTSRunMetrics) {
  let log = NormalizedTimingLog()
  let engine = NormalizedPrefixAligner()
  let options = try TTSWordAlignment(engine: engine, interval: 1) { await log.record($0) }
  let session = TTSSynthesisSession(backend)
  let report: TTSRunMetrics
  if online {
    report = try await session.online(
      requests, buffer: TTSPlaybackBuffer(), wordAlignment: options
    ) { await log.record($0) }
  } else {
    report = try await session.offline(requests, wordAlignment: options) {
      await log.record($0.audio)
    }
  }
  return (log, engine, report)
}

private func expectExactSourceRanges(_ updates: [TTSWordTimingUpdate]) {
  for update in updates {
    for word in update.words {
      let range = NSRange(
        location: word.sourceRangeUTF16.lowerBound, length: word.sourceRangeUTF16.count)
      #expect((update.sourceText as NSString).substring(with: range) == word.text)
    }
  }
}

struct TTSNormalizedAlignmentTests {
  @Test(arguments: [false, true])
  func mappingWorkIsIncludedInWallAndFirstAudioMetrics(online: Bool) async throws {
    let clock = NormalizedSessionClock()
    let backend = NormalizingNativeTTS(mappingClock: clock)
    let session = TTSSynthesisSession(backend, now: { clock.now() })
    let options = try TTSWordAlignment(engine: NormalizedPrefixAligner(), interval: 1) { _ in }
    let requests = [TTSRequest(.text("Next page."))]
    let report: TTSRunMetrics
    if online {
      report = try await session.online(
        requests, buffer: TTSPlaybackBuffer(), wordAlignment: options
      ) { _ in clock.advance(2) }
    } else {
      report = try await session.offline(requests, wordAlignment: options) { _ in clock.advance(2) }
    }
    #expect(report.firstAudioSeconds == 8)
    #expect(report.wallSeconds == (online ? 12 : 10))
    #expect(report.generationSeconds == report.wallSeconds)
  }

  @Test(arguments: [false, true])
  func expandedCurrencyKeepsEveryAudioPacketWithoutInventingSourceTimings(online: Bool) async throws
  {
    let requests = [
      TTSRequest(.text(NormalizedAlignmentFixture.currency)), TTSRequest(.text("Next page.")),
    ]
    let (log, engine, report) = try await runNormalizedTimingFixture(requests, online: online)
    let expectedPCM = try NormalizedAlignmentFixture.expectedPCM(requests)
    #expect(await log.pcm == expectedPCM)
    let updates = await log.updates
    let unavailable = updates.filter { $0.order == [0] }
    #expect(unavailable.count == 1)
    #expect(unavailable[0].sourceText == NormalizedAlignmentFixture.currency)
    #expect(unavailable[0].isFinal && !unavailable[0].complete)
    #expect(unavailable[0].words.isEmpty && unavailable[0].unavailableReason != nil)
    #expect(unavailable[0].audioOffsetSeconds == 0)
    let next = updates.filter { $0.order == [1] }
    #expect(next.last?.complete == true && next.last?.unavailableReason == nil)
    #expect(next.flatMap(\.words).map(\.text) == ["Next", "page."])
    #expect(next.allSatisfy { $0.audioOffsetSeconds == report.audioSeconds - 0.5 })
    #expect(await engine.transcripts == ["Next page."])
    expectExactSourceRanges(next)
  }

  @Test(arguments: [false, true])
  func equivalentNumberUnitsAcrossFragmentsRetainOriginalUTF16Ranges(online: Bool) async throws {
    let requests = [
      TTSRequest(.text(NormalizedAlignmentFixture.ordinary)), TTSRequest(.text("Next page.")),
    ]
    let (log, _, report) = try await runNormalizedTimingFixture(requests, online: online)
    let expectedPCM = try NormalizedAlignmentFixture.expectedPCM(requests)
    #expect(await log.pcm == expectedPCM)
    let updates = await log.updates
    #expect(updates.filter(\.isFinal).map(\.order) == [[0], [1]])
    #expect(updates.filter(\.isFinal).allSatisfy { $0.complete && $0.unavailableReason == nil })
    let original = updates.filter { $0.order == [0] }
    #expect(original.allSatisfy { $0.sourceText == NormalizedAlignmentFixture.ordinary })
    let number = try #require(original.flatMap(\.words).first { $0.text == "42" })
    #expect(number.sourceRangeUTF16 == 8..<10)
    #expect(number.startSeconds == 0.25 && number.endSeconds == 0.75)
    #expect(updates.filter { $0.order == [1] }.allSatisfy { $0.audioOffsetSeconds == 1.5 })
    #expect(report.audioSeconds == 2)
    expectExactSourceRanges(updates)
  }

  @Test func completionOrderUsesNormalizedChunkScopesForCurrency() async throws {
    let requests = [TTSRequest(.text(NormalizedAlignmentFixture.currency))]
    let log = NormalizedTimingLog()
    let options = try TTSWordAlignment(engine: NormalizedPrefixAligner(), interval: 1) {
      await log.record($0)
    }
    _ = try await TTSSynthesisSession(NormalizingNativeTTS()).offline(
      requests, delivery: .completionOrder, wordAlignment: options
    ) { await log.record($0.audio) }
    let updates = await log.updates
    #expect(updates.filter(\.isFinal).map(\.order) == [[0, 1], [0, 0]])
    #expect(updates.filter(\.isFinal).allSatisfy { $0.complete && $0.unavailableReason == nil })
    #expect(updates.allSatisfy { $0.audioOffsetSeconds == nil })
    #expect(
      updates.filter { $0.order == [0, 1] }.allSatisfy {
        $0.sourceText == NormalizedAlignmentFixture.normalizedPrice
      })
    #expect(updates.flatMap(\.words).contains { $0.text == "dollars" })
    #expect(!updates.flatMap(\.words).contains { $0.text.contains("$") })
    expectExactSourceRanges(updates)
  }

  @Test(arguments: [TTSAudioDelivery.sourceOrder, .completionOrder])
  func nonverbalTagsAreNotReportedAsSpokenWords(delivery: TTSAudioDelivery) async throws {
    let log = NormalizedTimingLog()
    let engine = NormalizedPrefixAligner()
    let options = try TTSWordAlignment(engine: engine, interval: 1) { await log.record($0) }
    let requests = [TTSRequest(.text(NormalizedAlignmentFixture.tagged))]
    _ = try await TTSSynthesisSession(NormalizingNativeTTS()).offline(
      requests, delivery: delivery, wordAlignment: options
    ) { await log.record($0.audio) }
    let expectedPCM = try NormalizedAlignmentFixture.expectedPCM(requests)
    #expect(await log.pcm == expectedPCM)
    #expect(await engine.transcripts.isEmpty)
    #expect(await log.updates.flatMap(\.words).isEmpty)
    #expect(await log.updates.last?.unavailableReason != nil)
    #expect(await log.updates.last?.complete == false)
  }

  @Test(arguments: [false, true])
  func explicitSpokenTextCanProvideSafeRangesForTaggedInput(online: Bool) async throws {
    let requests = [
      TTSRequest(.text(NormalizedAlignmentFixture.tagged), spokenText: "Hello there.")
    ]
    let (log, _, _) = try await runNormalizedTimingFixture(requests, online: online)
    let expectedPCM = try NormalizedAlignmentFixture.expectedPCM(requests)
    #expect(await log.pcm == expectedPCM)
    let updates = await log.updates
    #expect(updates.allSatisfy { $0.sourceText == "Hello there." })
    #expect(updates.flatMap(\.words).map(\.text) == ["Hello", "there."])
    #expect(updates.last?.complete == true && updates.last?.unavailableReason == nil)
    expectExactSourceRanges(updates)
  }

  @Test func optionalMappingFailureDoesNotFailAudioAndDisabledAlignmentDoesNoMapping() async throws
  {
    let requests = [TTSRequest(.text("Next page."))]
    let backend = NormalizingNativeTTS(.fails)
    let (log, engine, _) = try await runNormalizedTimingFixture(
      requests, online: false, backend: backend)
    let expectedPCM = try NormalizedAlignmentFixture.expectedPCM(requests)
    #expect(await log.pcm == expectedPCM)
    #expect(await engine.transcripts.isEmpty)
    #expect(
      await log.updates.last?.unavailableReason?.contains("Mapping fixture unavailable") == true)
    let disabled = NormalizingNativeTTS(.fails)
    _ = try await TTSSynthesisSession(disabled).offline(requests) { _ in }
    #expect(await disabled.mappingChecks == 0)
  }

  @Test func mappingCancellationStillCancelsTheRun() async throws {
    let log = NormalizedTimingLog()
    let options = try TTSWordAlignment(engine: NormalizedPrefixAligner(), interval: 1) {
      await log.record($0)
    }
    await #expect(throws: CancellationError.self) {
      try await TTSSynthesisSession(NormalizingNativeTTS(.cancels)).offline(
        [TTSRequest(.text("Next page."))], wordAlignment: options
      ) { await log.record($0.audio) }
    }
    #expect(await log.pcm.isEmpty)
  }
}
