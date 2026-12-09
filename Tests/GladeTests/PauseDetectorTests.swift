import Foundation
import Testing

@testable import Glade

private func frame(_ sample: Int64, _ probability: Float, samples: Int = 512) -> SpeechProbability {
  SpeechProbability(startSample: sample, sampleCount: samples, probability: probability)
}

@Test func pauseDetectorArmsAfterStreakAndEmitsAfterSilence() {
  var detector = STTPauseDetector()
  // Two speech frames are below the 3-frame arming streak.
  #expect(detector.consume(frame(0, 0.9)) == nil)
  #expect(detector.consume(frame(512, 0.9)) == nil)
  #expect(detector.consume(frame(1024, 0.1)) == nil)
  // A fresh streak of three arms (quiet run reset).
  #expect(detector.consume(frame(1536, 0.9)) == nil)
  #expect(detector.consume(frame(2048, 0.9)) == nil)
  #expect(detector.consume(frame(2560, 0.9)) == nil)
  // Silence accumulates; emit only after >2 s (32000 samples).
  var sample: Int64 = 3072
  var emitted: Int64?
  while sample < 40_000 {
    emitted = detector.consume(frame(sample, 0.1))
    if emitted != nil { break }
    sample += 512
  }
  #expect(emitted == sample + 512)
  // Disarmed after emit: further silence never re-emits.
  #expect(detector.consume(frame(sample + 512, 0.1)) == nil)
}

@Test func pauseDetectorDictationConfiguration() {
  var detector = STTPauseDetector(
    speechProbability: 0.5, armingFrames: 1, silenceSeconds: 1,
    forcedBreakpointAfterSeconds: nil)
  #expect(detector.consume(frame(0, 0.9)) == nil)
  // Band frame (0.35...0.5) resets the quiet run without emitting.
  #expect(detector.consume(frame(512, 0.4)) == nil)
  var sample: Int64 = 1024
  var emitted: Int64?
  while sample < 20_000 {
    emitted = detector.consume(frame(sample, 0.1))
    if emitted != nil { break }
    sample += 512
  }
  #expect(emitted != nil)
}

@Test func pauseDetectorForcedBreakpointUsesQuietestWindowPoint() {
  var detector = STTPauseDetector(
    speechProbability: 0.5, armingFrames: 1, silenceSeconds: 60,
    forcedBreakpointAfterSeconds: 0.2, forcedBreakpointWindowSeconds: 30)
  #expect(detector.consume(frame(0, 0.9)) == nil)
  // Continuous speech past the forced threshold emits at a past sample:
  // the end of the quietest frame in the recent window.
  var emitted: Int64?
  var sample: Int64 = 512
  while sample < 5000 {
    if let value = detector.consume(frame(sample, (sample == 1536 || sample == 2048) ? 0.4 : 0.9)) {
      emitted = value
      break
    }
    sample += 512
  }
  #expect(emitted == 1536)
}

@Test func downloadPlanFiltersAndValidatesGraphCompleteness() throws {
  let model = try GladeModelCatalog.model("cohere-2")
  let sidecars = model.speechDownloadFiles.filter {
    !$0.contains(".aimodel") && $0 != "LICENSE" && $0 != "README.md"
  }
  var siblings = sidecars.map { (path: $0, bytes: Int64(10)) }
  siblings += [
    (path: "encoder_0.aimodel/main.mlirb", bytes: 10),
    (path: "encoder_0.aimodel/main.hash", bytes: 10),
    (path: "encoder_0.aimodel/metadata.json", bytes: 10),
    (path: "unrelated.txt", bytes: 10),
  ]
  let plan = try model.downloadPlan(siblings: siblings, sha: "abc123")
  #expect(plan.revision == "abc123")
  #expect(plan.files.contains { $0.path == "encoder_0.aimodel/main.mlirb" })
  #expect(!plan.files.contains { $0.path == "unrelated.txt" })
  // Dropping a graph member breaks completeness.
  let broken = siblings.filter { $0.path != "encoder_0.aimodel/main.hash" }
  #expect(throws: STTError.self) {
    try model.downloadPlan(siblings: broken, sha: "abc123")
  }
  // Non-hex revisions are rejected.
  #expect(throws: STTError.self) {
    try model.downloadPlan(siblings: siblings, sha: "not-a-sha!")
  }
}
