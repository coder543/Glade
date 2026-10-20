import Foundation
import XCTest

@testable import GladeMingTiny

final class MingTinyBundleValidationTests: XCTestCase {
  func testNativeVoiceCatalogPreservesExactIdentifiersAndRejectsInvalidEntries() throws {
    let valid = [
      MingTinyModelBundle.Voice(id: "US_Stella", language: "en"),
      .init(id: "灵信远_中性", language: "zh"),
    ]
    XCTAssertNoThrow(try MingTinyModelBundle.Voice.validate(valid))
    XCTAssertThrowsError(try MingTinyModelBundle.Voice.validate(valid + [valid[0]]))
    XCTAssertThrowsError(try MingTinyModelBundle.Voice.validate([]))
    for bad in [
      MingTinyModelBundle.Voice(id: " US_James", language: "en"),
      .init(id: "US_James\nOther", language: "en"),
      .init(id: "US_James", language: "fr"),
    ] {
      XCTAssertThrowsError(try MingTinyModelBundle.Voice.validate([bad]))
    }
  }

  func testSpeakerHeaderRejectsIncorrectNamesShapesOffsetsAndTruncationWithoutLoading() throws {
    let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    let file = root.appending(path: "speaker-weights.safetensors")
    func write(name: String = "weight", shape: [Int] = [2], offset: Int = 0, payload: Int = 8)
      throws
    {
      let header = try JSONSerialization.data(withJSONObject: [
        name: ["dtype": "F32", "shape": shape, "data_offsets": [offset, offset + 8]],
        "__metadata__": ["description": "Model-free header fixture"],
      ])
      var length = UInt64(header.count).littleEndian
      var data = withUnsafeBytes(of: &length) { Data($0) }
      data.append(header)
      data.append(Data(repeating: 0, count: payload))
      try data.write(to: file)
    }
    try write()
    XCTAssertNoThrow(try MingTinySpeaker.validateWeightsFile(file, shapes: ["weight": [2]]))
    try write(name: "other")
    XCTAssertThrowsError(try MingTinySpeaker.validateWeightsFile(file, shapes: ["weight": [2]]))
    try write(shape: [1, 2])
    XCTAssertThrowsError(try MingTinySpeaker.validateWeightsFile(file, shapes: ["weight": [2]]))
    try write(offset: 4, payload: 12)
    XCTAssertThrowsError(try MingTinySpeaker.validateWeightsFile(file, shapes: ["weight": [2]]))
    try write(payload: 4)
    XCTAssertThrowsError(try MingTinySpeaker.validateWeightsFile(file, shapes: ["weight": [2]]))
    var oversized = UInt64.max.littleEndian
    try withUnsafeBytes(of: &oversized) { try Data($0).write(to: file) }
    XCTAssertThrowsError(try MingTinySpeaker.validateWeightsFile(file, shapes: ["weight": [2]]))
  }

  func testRequiredFilesRejectDirectoriesTraversalAndEscapedSymlinks() throws {
    let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: root) }
    try FileManager.default.createSymbolicLink(
      at: root.appending(path: "escaped"), withDestinationURL: URL(filePath: "/dev/null"))
    XCTAssertThrowsError(try MingTinyModelBundle.file("escaped", in: root))
    XCTAssertThrowsError(try MingTinyModelBundle.file("../metadata.json", in: root))
    XCTAssertThrowsError(try MingTinyModelBundle.file("/dev/null", in: root))
    XCTAssertThrowsError(try MingTinyModelBundle(directory: root))
  }
}
