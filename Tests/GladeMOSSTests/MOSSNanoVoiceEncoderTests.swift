import Foundation
import Glade
import XCTest

@testable import GladeMOSS

final class MOSSNanoVoiceEncoderTests: XCTestCase {
  func testCancelledImportDoesNotOpenModelOrReferenceAudio() async throws {
    let file = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
    try Data([0]).write(to: file)
    defer { try? FileManager.default.removeItem(at: file) }
    let voice = try TTSVoiceReference(audioURL: file)
    let encoder = MOSSNanoVoiceEncoder(
      encoderDirectory: URL(filePath: "/unused/encoder"),
      codecDirectory: URL(filePath: "/unused/codec"))
    let task = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return try await encoder.encode(voice)
    }
    do {
      _ = try await task.value
      XCTFail("Cancelled voice import succeeded")
    } catch { XCTAssertTrue(error is CancellationError) }
  }
}
