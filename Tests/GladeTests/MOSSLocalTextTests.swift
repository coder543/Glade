import XCTest

@testable import Glade

final class MOSSLocalTextTests: XCTestCase {
  private func processor() throws -> MOSSLocalTextProcessor {
    var bytes = Array(33...126) + Array(161...172) + Array(174...255)
    var scalars = bytes
    for byte in 0...255 where !bytes.contains(byte) {
      bytes.append(byte)
      scalars.append(256 + scalars.count - 188)
    }
    let vocabulary = Dictionary(
      uniqueKeysWithValues: zip(bytes, scalars).map { (String(UnicodeScalar($1)!), $0) })
    let data = try JSONSerialization.data(withJSONObject: [
      "model": ["type": "BPE", "vocab": vocabulary, "merges": [[String]]()]
    ])
    let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString + ".json")
    try data.write(to: url)
    defer { try? FileManager.default.removeItem(at: url) }
    return try MOSSLocalTextProcessor(tokenizerURL: url)
  }
  func testPromptPreservesPauseMarkupAndFinishesAtAudioStart() throws {
    let rows = try processor().prompt(text: "Hello [pause 0.5s] world!", language: "English")
    XCTAssertTrue(rows.count.isMultiple(of: 13))
    XCTAssertEqual(rows[0], 151644)
    XCTAssertEqual(rows[rows.count - 13], 151669)
    for start in stride(from: 0, to: rows.count, by: 13) {
      XCTAssertTrue(rows[start + 1..<start + 13].allSatisfy { $0 == 1024 })
    }
    let ids = stride(from: 0, to: rows.count, by: 13).map { rows[$0] }.filter { $0 < 256 }.map(
      UInt8.init)
    XCTAssertTrue(
      String(decoding: ids, as: UTF8.self).contains(
        "- Text:\nHello [pause 0.5s] world!\n</user_inst>"))
  }
  func testReferenceFramesAreAlignedWithoutDelaySlots() throws {
    let codes = (0..<24).map(Int32.init)
    let rows = try processor().prompt(text: "Hello.", referenceCodes: codes)
    let references = stride(from: 0, to: rows.count, by: 13).filter { rows[$0] == 151654 }
    XCTAssertEqual(references.count, 2)
    for (index, start) in references.enumerated() {
      XCTAssertEqual(
        Array(rows[start + 1..<start + 13]), Array(codes[index * 12..<index * 12 + 12]))
    }
    XCTAssertThrowsError(try processor().prompt(text: "Hello.", referenceCodes: [1, 2]))
    XCTAssertThrowsError(
      try processor().prompt(text: "Hello.", referenceCodes: Array(repeating: 1024, count: 12)))
  }
  func testStereoDurationCountsFramesInsteadOfScalarSamples() throws {
    let audio = try TTSAudio(pcm: Array(repeating: 0, count: 48000 * 2), sampleRate: 48000, channels: 2)
    XCTAssertEqual(audio.frameCount, 48000)
    XCTAssertEqual(audio.audioSeconds, 1)
  }
  func testNativePausesAddTheirOwnFrames() throws {
    let budget = MOSSGenerationBudget.standard
    XCTAssertGreaterThan(
      try MOSSLocalTextPlan.generationLimit("Hello [pause 20s] world.", budget: budget), 250)
    XCTAssertGreaterThan(
      try MOSSLocalTextPlan.generationLimit(
        "[pause 10s] Hello [pause 10.5s] world.", budget: budget), 257)
    XCTAssertThrowsError(
      try MOSSLocalTextPlan.generationLimit("Hello [pause 500s] world.", budget: budget))
  }
  func testAlignmentRequiresSpokenWordsForInlineControls() throws {
    XCTAssertNoThrow(
      try MOSSLocalTextPlan.validateAlignment(TTSRequest(.text("Hello world.")), budget: .standard))
    XCTAssertThrowsError(
      try MOSSLocalTextPlan.validateAlignment(
        TTSRequest(.text("Hello [pause 1s] world.")), budget: .standard))
    XCTAssertThrowsError(
      try MOSSLocalTextPlan.validateAlignment(
        TTSRequest(.text("/həloʊ/ world.")), budget: .standard))
    XCTAssertNoThrow(
      try MOSSLocalTextPlan.validateAlignment(
        TTSRequest(.text("Hello [pause 1s] world."), spokenText: "Hello world."), budget: .standard)
    )
    XCTAssertThrowsError(
      try MOSSLocalTextPlan.validateAlignment(
        TTSRequest(
          .text(String(repeating: "Hello [pause 100s] world. ", count: 10)),
          spokenText: "Hello world."), budget: .standard))
  }
  func testPartitionNeverBreaksInsideAnInlineControl() throws {
    XCTAssertThrowsError(try MOSSLocalTextPlan.partition("Hello.", count: 0))
    XCTAssertThrowsError(try MOSSLocalTextPlan.partition("Hello.", count: -1))
    XCTAssertEqual(try MOSSLocalTextPlan.partition("Hello.", count: 1), ["Hello."])
    XCTAssertEqual(try MOSSLocalTextPlan.partition("[pause 3.2s]", count: 2), ["[pause 3.2s]"])
    XCTAssertEqual(try MOSSLocalTextPlan.partition("/həloʊ meɪ/", count: 2), ["/həloʊ meɪ/"])
    XCTAssertEqual(try MOSSLocalTextPlan.partition("Before [pause 3.2s] after.", count: 2).count, 2)
    let text = "Before [pause 3.2s] after. More words."
    let parts = try MOSSLocalTextPlan.partition(text, count: 3)
    XCTAssertEqual(parts.joined(), text)
    XCTAssertEqual(parts.filter { $0.contains("[pause 3.2s]") }.count, 1)
    let long = String(repeating: "Hello [pause 100s] world. ", count: 10)
    let units = try MOSSLocalTextPlan.units(long)
    XCTAssertGreaterThan(units.count, 1)
    XCTAssertEqual(units.joined(), long)
    for unit in units {
      XCTAssertNoThrow(try MOSSLocalTextPlan.generationLimit(unit, budget: .standard))
    }
  }
}
