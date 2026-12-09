import Foundation
import Synchronization
import Testing

@testable import Glade

private func denseUnit(_ text: String, request: Int = 0, part: Int = 0, pause: Double = 0)
  -> MingTTSSequencePlan.Unit
{
  MingTTSSequencePlan.Unit(
    order: [request, part], request: TTSRequest(.text(text), seed: 42), task: .speech,
    prose: MingProsePlan.Unit(source: text, pauseBeforeSeconds: pause))
}

@Test func mingLiteralProseRetainsNumbersPunctuationAndEverySourceCharacter() throws {
  let sentence = "In 2143, 2,143 people paid $123.45 to the C.E. office. "
  let source =
    "First wrapped\nline.\n\n" + String(repeating: sentence, count: 10)
    + "[a quiet sigh] `Keep this` https://example.com."
  let units = try MingProsePlan.units(source)
  #expect(units.map(\.source).joined() == source)
  #expect(units.first?.text == "First wrapped line.")
  #expect(units.filter { $0.pauseBeforeSeconds > 0 }.count == 1)
  for needle in [
    "2143", "2,143", "$123.45", "C.E.", "[a quiet sigh]", "`Keep this`", "https://example.com.",
  ] {
    #expect(
      units.reduce(0) { $0 + $1.text.components(separatedBy: needle).count - 1 }
        == source.components(separatedBy: needle).count - 1)
  }
  #expect(throws: (any Error).self) { try MingProsePlan.units(" \n\n ") }
}

@Test func mingGroupingKeepsLongClausesAndShortSentencePrefixes() throws {
  let first = String(repeating: "previous ", count: 20) + "sentence."
  let second = "The vehicle, by the way, was recorded with its usual identification number."
  let units = try MingProsePlan.units(first + " " + second)
  #expect(units.map(\.source).joined() == first + " " + second)
  #expect(units.first?.text == first)
  #expect(units.dropFirst().map(\.text).joined(separator: " ") == second)
  let long = String(repeating: "unbroken ", count: 65) + "clause, followed by a short clause."
  #expect(
    try MingProsePlan.units(long).first?.text == String(repeating: "unbroken ", count: 65)
      + "clause,")
}

@Test func mingSequenceBatchesDistinctJobsWithoutBreakingTheirNoiseDependency() throws {
  let first = denseUnit("First fragment.")
  let second = denseUnit("Second fragment.", part: 1)
  let other = denseUnit("Independent job.", request: 1)
  var plan = MingTTSSequencePlan([[first, second], [other]])
  #expect(plan.batch(maximum: 4).map(\.order) == [[0, 0], [1, 0]])
  #expect(try plan.finish(other, frames: 17, stopped: true) == false)
  #expect(plan.batch(maximum: 4).map(\.order) == [[0, 0]])
  #expect(try plan.finish(first, frames: 91, stopped: true) == false)
  #expect(plan.batch(maximum: 4).map(\.order) == [[0, 1]])
  #expect(plan.batch(maximum: 4).first?.seed == first.seed)
  #expect(plan.completedFrames == [91, 17])
  #expect(try plan.finish(second, frames: 33, stopped: true) == false)
  #expect(plan.completedFrames == [124, 17])
  #expect(plan.batch(maximum: 4).isEmpty)
}

@Test func mingCappedRetriesRetainNoiseProgressOrderAndParagraphPauseExactlyOnce() throws {
  let source = "First balanced sentence. Second balanced sentence."
  let parent = denseUnit(source, pause: 0.6)
  let later = denseUnit("Later fragment.", part: 1)
  var plan = MingTTSSequencePlan([[parent, later]])
  #expect(try plan.finish(parent, frames: 250, stopped: false))
  let left = try #require(plan.batch(maximum: 4).first)
  #expect(left.order == [0, 0, 0])
  #expect(left.prose.pauseBeforeSeconds == 0.6)
  #expect(plan.completedFrames == [250])
  #expect(try plan.finish(left, frames: 50, stopped: true) == false)
  let right = try #require(plan.batch(maximum: 4).first)
  #expect(right.order == [0, 0, 1])
  #expect(right.prose.pauseBeforeSeconds == 0)
  #expect(left.prose.source + right.prose.source == source)
  #expect(plan.completedFrames == [300])
  #expect(try plan.finish(right, frames: 60, stopped: true) == false)
  #expect(plan.batch(maximum: 4).first?.order == later.order)
  #expect(plan.completedFrames == [360])
}

@Test func mingUnsplitableAndOutOfOrderCompletionsFail() throws {
  let word = denseUnit("Hello")
  var plan = MingTTSSequencePlan([[word]])
  #expect(throws: (any Error).self) { try plan.finish(word, frames: 10, stopped: false) }
  #expect(throws: (any Error).self) {
    try plan.finish(denseUnit("Wrong unit.", part: 1), frames: 10, stopped: true)
  }
  #expect(throws: (any Error).self) { try plan.finish(word, frames: 0, stopped: true) }
}

@Test func mingNoiseJumpMatchesSequentialDrawsAndIncludesPosteriorAndSolverRows() {
  for seed: UInt64 in [0, 42, .max] {
    for count in [0, 1, 64, 704, 9812] {
      var sequential = MingTTSRandom(state: seed)
      var jumped = sequential
      for _ in 0..<count { _ = sequential.normal() }
      jumped.advance(normals: UInt64(count))
      #expect(jumped.state == sequential.state)
      #expect(jumped.normal() == sequential.normal())
    }
    var sequential = MingTTSRandom(state: seed)
    for _ in 0..<(7 * 64 + 13 * 704) { _ = sequential.normal() }
    var resumed = MingTTSRandom(state: seed, referenceFrames: 7, completedFrames: 13)
    #expect(resumed.normal() == sequential.normal())
  }
}

@Test func mingSourceOrderSpoolsLaterJobsWithoutDelayingTheFirstJob() throws {
  let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
  try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  func chunk(_ order: [Int], samples: [Float]) throws -> TTSOutputChunk {
    TTSOutputChunk(
      order: order, input: .text("Original source."),
      audio: try TTSAudio(pcm: samples, sampleRate: 44100))
  }
  do {
    let queue = MingTTSOutputOrder(requestCount: 2, directory: directory)
    #expect(try queue.receive(try chunk([1, 0], samples: [2, 3])) == nil)
    #expect(try queue.receive(try chunk([0, 0], samples: [1]))?.audio.pcm == [1])
    queue.update(finished: [false, true])
    #expect(try queue.next() == nil)
    #expect(try queue.receive(try chunk([0, 1], samples: [4]))?.audio.pcm == [4])
    queue.update(finished: [true, true])
    let saved = try #require(try queue.next())
    #expect(saved.order == [1, 0])
    #expect(saved.input == .text("Original source."))
    #expect(saved.audio.pcm == [2, 3])
    #expect(try queue.next() == nil)
  }
  #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)
  do {
    let cancelled = MingTTSOutputOrder(requestCount: 2, directory: directory)
    _ = try cancelled.receive(chunk([1, 0], samples: [9]))
  }
  #expect(try FileManager.default.contentsOfDirectory(atPath: directory.path).isEmpty)
}

@Test func mingPlaybackCountsCappedAttemptTimeUntilSuccessfulAudio() async throws {
  let clock = Mutex(0.0)
  let buffer = TTSPlaybackBuffer(adaptive: .standard, now: { clock.withLock { $0 } })
  try await buffer.attach()
  let playback = MingTTSPlayback(buffer)
  try await playback.beginBatch()
  clock.withLock { $0 += 3 }
  // No successful audio from the first attempt: the retry keeps its clock.
  try await playback.beginBatch()
  clock.withLock { $0 += 1 }
  await playback.generated(seconds: 2)
  #expect(await buffer.status.observedPlayableRTFx == 0.5)
  await buffer.finish()
}

@Test func mingStoredAudioDeliveryHonorsDemandAndCancellation() async throws {
  let buffer = try TTSPlaybackBuffer(lowWaterSeconds: 1, highWaterSeconds: 2)
  try await buffer.attach()
  let playback = MingTTSPlayback(buffer)
  await buffer.receivedAudio(seconds: 2)
  await buffer.completedUnit()
  let events = await buffer.updates()
  let delivery = Task { try await playback.beforeDelivery() }
  for await state in events { if state.state == .waitingForPlayback { break } }
  #expect(!(await buffer.canAdmit))
  try await buffer.updatePlaybackPosition(seconds: 1.5)
  try await delivery.value
  await buffer.receivedAudio(seconds: 2)
  await buffer.completedUnit()
  let cancelledEvents = await buffer.updates()
  let cancelled = Task { try await playback.beforeDelivery() }
  for await state in cancelledEvents { if state.state == .waitingForPlayback { break } }
  cancelled.cancel()
  do {
    try await cancelled.value
    Issue.record("Cancelled spool delivery did not cancel")
  } catch is CancellationError {} catch { Issue.record("Unexpected cancellation error: \(error)") }
  await buffer.finish()
}
